"""The registry of viz builders (PHASE_II P31.1.01, P31.1.03, P31.1.06): parameter schema, builder, independent recomputation, code identity.

``render(key, raw_params)`` is the only way a spec is made: it validates the request against the builder's parameter schema (strict types, ranges from the schema, unknown keys refused), calls the
builder, adds the provenance block (request hash, code identity) and validates the whole spec. ``describe()`` publishes the schemas so the browser generates its controls from them.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import sys
import types

from . import builders, recompute
from .spec import SCHEMA, VizError, digest, validate

SEED = {"key": "seed", "label": "Seed", "type": "int", "min": 0, "max": builders.SEED_MAX, "default": 7, "step": 1, "help": "Seed of the pseudo-random generator; the same seed gives the same figure"}


def _p(key, label, typ, lo, hi, default, step=None, help="") -> dict:
    return {"key": key, "label": label, "type": typ, "min": lo, "max": hi, "default": default, "step": step if step is not None else (1 if typ == "int" else "any"), "help": help}


REGISTRY = {
    "ou_paths": {"title": "Ornstein-Uhlenbeck sample paths", "version": 1, "fn": builders.ou_paths, "origin": "synthetic_simulation", "params": [
        _p("x0", "Start x0", "float", -10.0, 10.0, 2.0), _p("theta", "Mean-reversion speed theta", "float", 0.05, 10.0, 1.5, help="Per year; the half-life is ln 2 / theta"),
        _p("mu", "Long-run mean mu", "float", -5.0, 5.0, 0.0), _p("sigma", "Volatility sigma", "float", 0.05, 5.0, 0.8), _p("horizon", "Horizon (years)", "float", 0.1, 20.0, 5.0),
        _p("steps", "Time steps", "int", 5, 400, 100), _p("n_paths", "Simulated paths", "int", 10, 2000, 400), _p("n_display", "Paths drawn", "int", 1, 12, 8, help="Only the first paths are drawn; statistics use all of them"),
        _p("band_sd", "Band half-width (sd)", "float", 0.5, 4.0, 2.0), SEED]},
    "normal_density": {"title": "Normal density: histogram against analytical", "version": 1, "fn": builders.normal_density, "origin": "synthetic_simulation", "params": [
        _p("mu", "Mean mu", "float", -10.0, 10.0, 0.0), _p("sigma", "Standard deviation sigma", "float", 0.05, 10.0, 1.0), _p("n", "Draws", "int", 50, 20000, 2000), _p("bins", "Bins", "int", 5, 100, 30), SEED]},
    "normal_cdf": {"title": "Normal CDF: empirical against analytical", "version": 1, "fn": builders.normal_cdf, "origin": "synthetic_simulation", "params": [
        _p("mu", "Mean mu", "float", -10.0, 10.0, 0.0), _p("sigma", "Standard deviation sigma", "float", 0.05, 10.0, 1.0), _p("n", "Draws", "int", 50, 20000, 500), _p("bins", "Grid intervals", "int", 5, 200, 60), SEED]},
    "sequential_eprocess": {"title": "Sequential e-process of a simulated series", "version": 1, "fn": builders.sequential_eprocess, "origin": "synthetic_simulation", "params": [
        _p("n", "Observations", "int", 20, 2000, 250), _p("true_mean", "True mean (simulation)", "float", -0.3, 0.3, 0.02, help="The mean the simulator draws around; the null tested is mean <= 0"),
        _p("sd", "Standard deviation (simulation)", "float", 0.001, 0.5, 0.1), _p("bound", "Declared bound", "float", 0.05, 1.0, 0.3, help="Observations are clipped to [-bound, bound]"),
        _p("alpha", "Level alpha", "float", 0.001, 0.5, 0.05), SEED]},
}
for _k, _e in REGISTRY.items():
    _e["recompute"] = recompute.RECOMPUTE[_k]


_LIBRARIES = ("numpy", "scipy", "pandas")


def _names(code: types.CodeType) -> set:
    out = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= _names(c)
    return out


def _is_own(obj) -> bool:
    """A function whose code is ours to hash: anything not from the standard library or a third-party numerical library (a test double patched in place of a library function counts, so replacing a callee changes the identity)."""
    top = (getattr(obj, "__module__", None) or "").split(".")[0]
    return inspect.isfunction(obj) and top not in sys.stdlib_module_names and top not in _LIBRARIES and top != ""


def closure(fn) -> dict:
    """Every function the builder can call, found by name through the module globals (directly, or as an attribute of a module imported by the builder), followed recursively: ``{qualified name: sha256 of source}``."""
    found, todo = {}, [inspect.unwrap(fn)]
    while todo:
        f = todo.pop()
        name = f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', repr(f))}"
        if name in found:
            continue
        try:
            found[name] = hashlib.sha256(inspect.getsource(f).encode("utf-8")).hexdigest()
        except (OSError, TypeError):
            found[name] = "source unavailable"
        names, g = _names(f.__code__), f.__globals__
        for nm in names:
            obj = g.get(nm)
            if inspect.ismodule(obj) and obj.__name__.split(".")[0] not in _LIBRARIES and obj.__name__.split(".")[0] not in sys.stdlib_module_names:
                todo += [inspect.unwrap(o) for o in (getattr(obj, a, None) for a in names) if _is_own(o)]
            elif _is_own(obj):
                todo.append(inspect.unwrap(obj))
    return found


def code_identity(key: str) -> dict:
    """The builder's own source digest plus a digest of its call closure (the library functions it calls and the versions of numpy / scipy): a change to ``simulate_ou`` changes ``closure_sha256``."""
    import numpy
    import scipy

    e = REGISTRY[key]
    src = inspect.getsource(e["fn"])
    parts = sorted(closure(e["fn"]).items()) + [("lib.numpy", numpy.__version__), ("lib.scipy", scipy.__version__)]
    return {"builder": key, "version": e["version"], "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
            "closure_sha256": hashlib.sha256("\n".join(f"{k}:{v}" for k, v in parts).encode("utf-8")).hexdigest(), "closure": [k for k, _ in parts]}


def describe() -> dict:
    return {"schema": SCHEMA, "builders": [{"key": k, "title": e["title"], "version": e["version"], "origin_class": e["origin"], "params": e["params"]} for k, e in REGISTRY.items()]}


def normalise(key: str, raw) -> dict:
    """The request parameters, every one present, typed and inside its range: unknown keys, booleans, strings, NaN and out-of-range numbers are refused (nothing is clipped or coerced)."""
    if key not in REGISTRY:
        raise VizError(f"builder must be one of {sorted(REGISTRY)}")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise VizError("params must be an object")
    schema = {p["key"]: p for p in REGISTRY[key]["params"]}
    extra = set(raw) - set(schema)
    if extra:
        raise VizError(f"{key} has no parameter {sorted(extra)[0]!r}; it takes {sorted(schema)}")
    out = {}
    for k, p in schema.items():
        v = raw.get(k, p["default"])
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
            raise VizError(f"{k} must be a finite number")
        if p["type"] == "int":
            if isinstance(v, float):
                if not v.is_integer():
                    raise VizError(f"{k} must be a whole number")
                v = int(v)
        else:
            try:
                v = float(v) + 0.0                                                        # + 0.0 turns -0.0 into 0.0: one request, one hash
            except OverflowError:
                raise VizError(f"{k} must be between {p['min']} and {p['max']}") from None
        if not p["min"] <= v <= p["max"]:
            raise VizError(f"{k} must be between {p['min']} and {p['max']}")
        out[k] = v
    if "n_display" in out and "n_paths" in out and out["n_display"] > out["n_paths"]:
        out["n_display"] = out["n_paths"]                                                  # normalisation rule: cannot draw more paths than were simulated; the hash and the echo use the value that is used
    return out


def request_hash(key: str, params: dict) -> str:
    return digest({"builder": key, "params": params})


def render(key: str, raw_params) -> dict:
    params = normalise(key, raw_params)
    body = REGISTRY[key]["fn"](**params)
    spec = {"schema": SCHEMA, "kind": "line", "title": body["title"], "subtitle": body["subtitle"], "builder": key,
            "origin": {"class": body["origin_class"], "data_source": body["data_source"]},
            "provenance": {"request_hash": request_hash(key, params), "code_identity": code_identity(key), "seed": body["seed"], "dataset_id": body["dataset_id"], "method_key": body["method_key"], "data_as_of": body["data_as_of"]},
            "axes": body["axes"], "series": body["series"], "transforms": body["transforms"], "uncertainty": body["uncertainty"], "statistics": body["statistics"], "annotations": body["annotations"],
            "assumptions": body["assumptions"], "caveats": body["caveats"], "parameters": body["parameters"]}
    return validate(spec)
