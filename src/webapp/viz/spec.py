"""The canonical visualisation specification (PHASE_II P31.1.01, P31.1.02): a typed, server-side description of one figure.

A *viz spec* is a plain JSON object. It is built by a registered builder (``builders.py``), validated here, serialised canonically (sorted keys, no whitespace, finite numbers only, shortest
round-trip floats) and hashed (``spec_hash``). The browser draws what the spec says and nothing else; it never computes a research number.

Origin (the machine-checked label of where the numbers come from) is mandatory. The eight classes, with the data source each one may rest on:

=======================  ==========================================================  ===============
class                    meaning                                                     data source
=======================  ==========================================================  ===============
analytical               a closed-form formula evaluated at the request parameters   closed_form
numerical                a deterministic numerical method (quadrature, ODE, solver)  closed_form
synthetic_simulation     pseudo-random draws from a model with a known law           simulator
simulation_recovery      a method run on simulated data to recover a known truth     simulator
historical_descriptive   a description of stored historical observations             dataset
retrospective_oos        a retrospective out-of-sample result on stored history      dataset
user_supplied            numbers the user typed or uploaded                          user_input
live                     live observations                                           live_feed
=======================  ==========================================================  ===============

A spec whose class contradicts its data source (a simulator labelled ``historical_descriptive``), a simulation without a seed, a dataset class without a dataset id, a spec with two different
non-analytical classes in its series, or a spec with no origin at all is refused: :class:`VizError`. Unknown fields are refused at every level.

The proof that a payload's numbers are genuine lives in ``proof.py`` / ``registry.py`` (independent recomputation), ``lint.py`` (no hard-coded research outputs) and the browser parity tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

SCHEMA = "viz-spec/1"
KINDS = ("line",)
ORIGINS = ("analytical", "numerical", "synthetic_simulation", "simulation_recovery", "historical_descriptive", "retrospective_oos", "user_supplied", "live")
DATA_SOURCES = {"closed_form": ("analytical", "numerical"), "simulator": ("synthetic_simulation", "simulation_recovery"), "dataset": ("historical_descriptive", "retrospective_oos"),
                "user_input": ("user_supplied",), "live_feed": ("live",)}
NEUTRAL = ("analytical", "numerical")                                         # may overlay any other class (a closed-form curve over simulated paths)
NEEDS_SEED = ("synthetic_simulation", "simulation_recovery")
NEEDS_DATASET = ("historical_descriptive", "retrospective_oos", "live")
ROLES = ("simulated_path", "simulated_aggregate", "analytical", "estimate", "threshold", "reference", "data")
SCALES = ("linear", "log")
TRANSFORMS = ("identity", "log10", "mean_over_paths", "analytical_formula", "downsample_display", "histogram_density", "empirical_cdf", "cumulative_log_capital", "quantile")
UNCERTAINTY = ("analytical_band", "confidence", "credible", "prediction", "bootstrap", "conformal", "confidence_sequence", "simulation_interval")
MAX_POINTS = 5000
MAX_SERIES = 40
MAX_TEXT = 600

_ID = re.compile(r"^[a-z][a-z0-9_]{0,40}\Z")
_HASH = re.compile(r"^[0-9a-f]{64}\Z")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}\Z")


class VizError(ValueError):
    """A visualisation spec (or a request to render one) that must not be drawn or exported."""


# ------------------------------------------------------------------------------------------------------------------------------------ strict readers
def _obj(x, name: str, required: set, optional: set = frozenset()) -> dict:
    if not isinstance(x, dict):
        raise VizError(f"{name} must be an object")
    extra = set(x) - required - set(optional)
    if extra:
        raise VizError(f"{name} has an unknown field {sorted(extra)[0]!r}")
    missing = required - set(x)
    if missing:
        raise VizError(f"{name} is missing {sorted(missing)[0]!r}")
    return x


def _text(x, name: str, allow_empty: bool = False) -> str:
    if not isinstance(x, str) or (not x and not allow_empty) or len(x) > MAX_TEXT or any(ord(c) < 32 for c in x):
        raise VizError(f"{name} must be a text of at most {MAX_TEXT} characters without control characters")
    return x


def _number(x, name: str, nullable: bool = False):
    if x is None and nullable:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise VizError(f"{name} must be a finite number{' or null' if nullable else ''}")
    return x


def _numbers(x, name: str, n: int | None = None) -> list:
    if not isinstance(x, list) or not x or len(x) > MAX_POINTS or (n is not None and len(x) != n):
        raise VizError(f"{name} must be a list of 1 to {MAX_POINTS} finite numbers" + (f" with {n} entries" if n is not None else ""))
    for i, v in enumerate(x):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise VizError(f"{name}[{i}] must be a finite number (NaN, infinity, booleans and strings are refused)")
    return x


def _one_of(x, options, name: str) -> str:
    if not isinstance(x, str) or x not in options:
        raise VizError(f"{name} must be one of {list(options)}")
    return x


# ------------------------------------------------------------------------------------------------------------------------------------ validation
def validate(spec) -> dict:
    """Return ``spec`` (unchanged) when it is a valid, fully labelled viz spec; raise :class:`VizError` otherwise. Nothing is repaired or defaulted."""
    top = {"schema", "kind", "title", "subtitle", "builder", "origin", "provenance", "axes", "series", "transforms", "uncertainty", "statistics", "annotations", "assumptions", "caveats", "parameters"}
    if isinstance(spec, dict) and "origin" not in spec:
        raise VizError("a visualisation without a declared origin class cannot be drawn or exported: add origin = {class, data_source}")
    s = _obj(spec, "spec", top)
    if s["schema"] != SCHEMA:
        raise VizError(f"schema must be {SCHEMA!r}")
    _one_of(s["kind"], KINDS, "kind")
    _text(s["title"], "title")
    _text(s["subtitle"], "subtitle", allow_empty=True)
    _text(s["builder"], "builder")

    o = _obj(s["origin"], "origin", {"class", "data_source"})
    cls = _one_of(o["class"], ORIGINS, "origin.class")
    src = _one_of(o["data_source"], tuple(DATA_SOURCES), "origin.data_source")
    if cls not in DATA_SOURCES[src]:
        raise VizError(f"origin.class {cls!r} contradicts origin.data_source {src!r} (a {src} can only be labelled {list(DATA_SOURCES[src])}): a synthetic result can never be labelled empirical")

    p = _obj(s["provenance"], "provenance", {"request_hash", "code_identity", "seed", "dataset_id", "method_key", "data_as_of"})
    if not isinstance(p["request_hash"], str) or not _HASH.match(p["request_hash"]):
        raise VizError("provenance.request_hash must be a sha256 hex digest")
    ci = _obj(p["code_identity"], "provenance.code_identity", {"builder", "version", "source_sha256", "closure_sha256", "closure"})
    if not isinstance(ci["closure_sha256"], str) or not _HASH.match(ci["closure_sha256"]) or not isinstance(ci["closure"], list) or not all(isinstance(c, str) for c in ci["closure"]):
        raise VizError("provenance.code_identity needs the sha256 of the call closure and the list of closure members")
    _text(ci["builder"], "provenance.code_identity.builder")
    if isinstance(ci["version"], bool) or not isinstance(ci["version"], int) or ci["version"] < 1 or not isinstance(ci["source_sha256"], str) or not _HASH.match(ci["source_sha256"]):
        raise VizError("provenance.code_identity needs an integer version >= 1 and a sha256 source digest")
    seed = p["seed"]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 63):
        raise VizError("provenance.seed must be a non-negative integer or null")
    if p["dataset_id"] is not None:
        _text(p["dataset_id"], "provenance.dataset_id")
    _text(p["method_key"], "provenance.method_key")
    if p["data_as_of"] is not None and (not isinstance(p["data_as_of"], str) or not _DATE.match(p["data_as_of"])):
        raise VizError("provenance.data_as_of must be a date such as '2030-02-28' or null")
    if p["data_as_of"] is not None:
        from ...utils.timeparse import parse_time

        parse_time(p["data_as_of"], "provenance.data_as_of", VizError)
    if cls in NEEDS_SEED and seed is None:
        raise VizError(f"origin class {cls!r} needs provenance.seed: a simulation without its seed is not reproducible")
    if cls in NEEDS_DATASET and p["dataset_id"] is None:
        raise VizError(f"origin class {cls!r} needs provenance.dataset_id: an empirical figure must name its dataset")
    if cls in NEUTRAL and p["dataset_id"] is not None:
        raise VizError(f"origin class {cls!r} is computed from the request parameters alone and cannot name a dataset")

    ax = _obj(s["axes"], "axes", {"x", "y"})
    for k in ("x", "y"):
        a = _obj(ax[k], f"axes.{k}", {"label", "unit", "scale"})
        _text(a["label"], f"axes.{k}.label")
        _text(a["unit"], f"axes.{k}.unit", allow_empty=True)
        _one_of(a["scale"], SCALES, f"axes.{k}.scale")

    ser = s["series"]
    if not isinstance(ser, list) or not 1 <= len(ser) <= MAX_SERIES:
        raise VizError(f"series must be a list of 1 to {MAX_SERIES} series")
    ids, classes = set(), set()
    for i, e in enumerate(ser):
        e = _obj(e, f"series[{i}]", {"id", "name", "role", "origin", "x", "y", "lo", "hi"})
        if not isinstance(e["id"], str) or not _ID.match(e["id"]) or e["id"] in ids:
            raise VizError(f"series[{i}].id must be a unique lower-case identifier")
        ids.add(e["id"])
        _text(e["name"], f"series[{i}].name")
        _one_of(e["role"], ROLES, f"series[{i}].role")
        sc = _one_of(e["origin"], ORIGINS, f"series[{i}].origin")
        if sc not in NEUTRAL:
            classes.add(sc)
        n = len(_numbers(e["x"], f"series[{i}].x"))
        _numbers(e["y"], f"series[{i}].y", n)
        if (e["lo"] is None) != (e["hi"] is None):
            raise VizError(f"series[{i}]: lo and hi go together")
        if e["lo"] is not None:
            _numbers(e["lo"], f"series[{i}].lo", n)
            _numbers(e["hi"], f"series[{i}].hi", n)
            if any(a > b for a, b in zip(e["lo"], e["hi"])):
                raise VizError(f"series[{i}]: a band's lo must not exceed its hi")
        if ax["x"]["scale"] == "log" and any(v <= 0 for v in e["x"]) or ax["y"]["scale"] == "log" and any(v <= 0 for v in e["y"]):
            raise VizError(f"series[{i}]: a log axis cannot show non-positive values")
    xs0 = ser[0]["x"]
    if any(e["x"] != xs0 for e in ser):
        raise VizError("every series of a 'line' figure must share one x grid (the Table view has one x column)")
    if len(classes) > 1:
        raise VizError(f"a figure cannot mix origin classes {sorted(classes)}: split it, or label the whole figure with one class")
    if classes and cls not in classes:
        raise VizError(f"origin.class {cls!r} differs from the class of its data series {sorted(classes)}")
    if not classes and cls not in NEUTRAL:
        raise VizError(f"origin.class {cls!r} but every series is labelled analytical or numerical")
    if cls in NEUTRAL and classes:
        raise VizError(f"origin.class {cls!r} but a series is labelled {sorted(classes)}")

    tr = s["transforms"]
    if not isinstance(tr, list) or len(tr) > 200:
        raise VizError("transforms must be a list")
    for i, t in enumerate(tr):
        t = _obj(t, f"transforms[{i}]", {"target", "op", "detail"})
        if t["target"] not in ids:
            raise VizError(f"transforms[{i}].target names no series")
        _one_of(t["op"], TRANSFORMS, f"transforms[{i}].op")
        _text(t["detail"], f"transforms[{i}].detail")
    undeclared = [e["id"] for e in ser if e["role"] in ("simulated_aggregate", "estimate", "analytical") and not any(t["target"] == e["id"] for t in tr)]
    if undeclared:
        raise VizError(f"series {undeclared[0]!r} is derived (aggregate, estimate or formula) and needs a transforms declaration naming how")

    un = s["uncertainty"]
    if not isinstance(un, list) or len(un) > 100:
        raise VizError("uncertainty must be a list")
    for i, u in enumerate(un):
        u = _obj(u, f"uncertainty[{i}]", {"target", "type", "level", "method", "note"})
        if u["target"] not in ids:
            raise VizError(f"uncertainty[{i}].target names no series")
        _one_of(u["type"], UNCERTAINTY, f"uncertainty[{i}].type")
        if u["level"] is not None:
            lv = _number(u["level"], f"uncertainty[{i}].level")
            if not 0 < lv < 1:
                raise VizError(f"uncertainty[{i}].level must be strictly between 0 and 1")
        _text(u["method"], f"uncertainty[{i}].method")
        _text(u["note"], f"uncertainty[{i}].note", allow_empty=True)
    for e in ser:
        if e["lo"] is not None and not any(u["target"] == e["id"] for u in un):
            raise VizError(f"series {e['id']!r} draws a band: declare its uncertainty semantics (type, level, method)")

    st = s["statistics"]
    if not isinstance(st, list) or len(st) > 100:
        raise VizError("statistics must be a list")
    keys = set()
    for i, e in enumerate(st):
        e = _obj(e, f"statistics[{i}]", {"key", "label", "value", "unit"})
        if not isinstance(e["key"], str) or not _ID.match(e["key"]) or e["key"] in keys:
            raise VizError(f"statistics[{i}].key must be a unique lower-case identifier")
        keys.add(e["key"])
        _text(e["label"], f"statistics[{i}].label")
        _number(e["value"], f"statistics[{i}].value", nullable=True)
        _text(e["unit"], f"statistics[{i}].unit", allow_empty=True)
    an = s["annotations"]
    if not isinstance(an, list) or len(an) > 50:
        raise VizError("annotations must be a list")
    for i, a in enumerate(an):
        a = _obj(a, f"annotations[{i}]", {"kind", "value", "label"})
        _one_of(a["kind"], ("hline", "vline"), f"annotations[{i}].kind")
        _number(a["value"], f"annotations[{i}].value")
        _text(a["label"], f"annotations[{i}].label")
    for k in ("assumptions", "caveats"):
        v = s[k]
        if not isinstance(v, list) or len(v) > 30:
            raise VizError(f"{k} must be a list of texts")
        for i, t in enumerate(v):
            _text(t, f"{k}[{i}]")
    if not s["assumptions"]:
        raise VizError("a figure must list its assumptions")
    par = s["parameters"]
    if not isinstance(par, dict) or len(par) > 40:
        raise VizError("parameters must be an object")
    for k, v in par.items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float, str)) or (isinstance(v, float) and not math.isfinite(v)):
            raise VizError("parameters hold finite numbers or texts only")
    return s


# ------------------------------------------------------------------------------------------------------------------------------------ canonical form
def canonical(obj) -> str:
    """Deterministic JSON: sorted keys, no whitespace, shortest round-trip floats, no NaN or infinity (a ValueError otherwise), ASCII only."""
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except ValueError:
        raise VizError("a non-finite number cannot be serialised") from None


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode("ascii")).hexdigest()


def spec_hash(spec: dict) -> str:
    return digest(validate(spec))


# ------------------------------------------------------------------------------------------------------------------------------------ export provenance (P31.1.04)
def export_header(spec: dict, spec_digest: str | None = None) -> list[list[str]]:
    """The provenance lines every export file carries, as ``[key, value]`` pairs: the same text goes into the CSV comment lines, the SVG ``<desc>`` / ``<metadata>`` and the PNG caption."""
    s = validate(spec)
    p, o = s["provenance"], s["origin"]
    rows = [["title", s["title"]], ["origin", o["class"]], ["data_source", o["data_source"]], ["builder", s["builder"]], ["method_key", p["method_key"]], ["request_hash", p["request_hash"]],
            ["code_identity", f"{p['code_identity']['builder']} v{p['code_identity']['version']} sha256:{p['code_identity']['source_sha256']}"], ["seed", "none" if p["seed"] is None else str(p["seed"])],
            ["dataset_id", p["dataset_id"] or "none"], ["data_as_of", p["data_as_of"] or "none"], ["spec_hash", spec_digest or digest(s)],
            ["code_closure", f"sha256:{p['code_identity']['closure_sha256']} ({len(p['code_identity']['closure'])} members)"], ["parameters", canonical(s["parameters"])]]
    for k in ("x", "y"):
        a = s["axes"][k]
        rows.append([f"axis_{k}", f"{a['label']} | unit: {a['unit'] or 'none'} | scale: {a['scale']}"])
    for e in s["series"]:
        rows.append(["series", f"{e['id']} | {e['name']} | role: {e['role']} | origin: {e['origin']}" + (" | band: lo, hi" if e["lo"] is not None else "")])
    for u in s["uncertainty"]:
        rows.append(["uncertainty", f"{u['target']}: {u['type']}, level {'n/a' if u['level'] is None else u['level']}, {u['method']}"])
    if not s["uncertainty"]:
        rows.append(["uncertainty", "none declared: no interval or band is drawn"])
    return rows
