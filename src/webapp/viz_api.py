"""The mathematical visualisation framework's endpoints (PHASE_II P31.1.01-06).

``GET  /api/viz/catalog``   the registered builders with their parameter schemas (type, range, default, step): the browser generates its controls from this and sends nothing outside it
``POST /api/viz/render``    ``{builder, params}``: build, validate and hash one viz spec (the calculation runs on the server; a change of a control is a new request)
``POST /api/viz/export``    ``{builder, params, format: csv|json}``: the same spec as a file body with the provenance header
``POST /api/viz/validate``  ``{spec}``: whether an arbitrary spec is fully labelled and valid (the fail-closed check the browser also applies); the reason when it is not
``POST /api/viz/prove``     ``{builder, params}``: the layer-1 proof: the payload against the independent recomputation (a report, not a certificate of scientific validity)
``POST /api/viz/reproduce`` ``{spec}``: an exported or posted spec is re-made from its OWN declared builder and parameters and compared with it: an edited number, a made-up request hash or a changed
                            parameter echo is reported (``reproduced`` false and the parts that differ). ``validate`` only checks labelling; this checks genuineness against the platform's own calculation.

Parameters are strict: unknown keys, booleans, strings, NaN and out-of-range numbers are a 400. Nothing is stored or fetched.
"""

from __future__ import annotations

from ..assets import common
from .api import ApiError
from .payload import clean
from .typed import only
from .viz import export, proof, registry
from ..dataplatform import gate as licence_gate
from .viz.spec import DATA_SOURCES, VizError, canonical, digest, export_header, validate

NOTE = ("Mathematical visualisation. Every figure carries a declared origin class; a figure labelled synthetic_simulation was generated with the seed shown and is not market data. "
        "The proof compares numbers with an independent recomputation: it detects fabricated or mis-transformed numbers, not an invalid model.")


_NUM_FIELDS = {"series": ("x", "y", "lo", "hi"), "statistics": ("value",), "annotations": ("value",), "uncertainty": ("level",)}


def _numbers_of(items, field):
    return [[it.get(k) for k in _NUM_FIELDS[field]] for it in items] if isinstance(items, list) else items


def _reasons(spec: dict, fresh: dict, differs: list) -> list:
    """Say what actually differs: the numbers, the names and labels around unchanged numbers, or other text."""
    out = []
    for f in ("series", "statistics", "annotations", "uncertainty"):
        if f not in differs:
            continue
        if canonical(_numbers_of(spec.get(f), f)) != canonical(_numbers_of(fresh.get(f), f)):
            out.append(f"numbers differ in {f}: they are not what this platform calculates for the declared builder and parameters")
        else:
            out.append(f"the labels, names or structure of {f} differ from what this platform produces; the numbers in {f} are unchanged")
    text = [f for f in differs if f not in _NUM_FIELDS and f != "provenance"]
    if text:
        out.append(f"text or structure differs from what this platform produces: {', '.join(text)}")
    return out


_PART_OF_SOURCE = {"closed_form": "model", "simulator": "simulated", "dataset": "platform", "user_input": "user_file", "live_feed": "downloaded"}


def _part_of_class(cls) -> str:
    """The envelope part (and so the provenance kind) that is true of a figure of this origin class. Unknown or missing: ``mixed``, which a page reads as 'origin not declared' (fail closed), never as real prices."""
    for src, classes in DATA_SOURCES.items():
        if isinstance(cls, str) and cls in classes:
            return _PART_OF_SOURCE.get(src, "mixed")
    return "mixed"


def _part_of_spec(spec) -> str:
    o = spec.get("origin") if isinstance(spec, dict) else None
    return _part_of_class(o.get("class") if isinstance(o, dict) else None)


class VizApi:
    def __init__(self, app=None, ml=None):
        self.app = app

    def get_routes(self) -> dict:
        return {"/api/viz/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {"/api/viz/render": self.render, "/api/viz/export": self.export, "/api/viz/validate": self.validate, "/api/viz/prove": self.prove, "/api/viz/reproduce": self.reproduce}

    @staticmethod
    def _env(kind: str, data: dict, part: str = "viz", warnings=None) -> dict:
        return clean(common.envelope(kind, data, {"viz": part}, warnings or [], None, [NOTE]))

    def catalog(self, q: dict) -> dict:
        if q:
            raise ApiError("/api/viz/catalog takes no settings")
        parts = {_part_of_class(e["origin"]) for e in registry.REGISTRY.values()}
        return self._env("viz_catalog", registry.describe(), parts.pop() if len(parts) == 1 else "mixed")

    @staticmethod
    def _request(body: dict, extra: set = frozenset()):
        only(body, {"builder", "params"} | set(extra), "/api/viz")
        key = body.get("builder")
        if not isinstance(key, str):
            raise ApiError("builder must be a text")
        try:
            return key, registry.normalise(key, body.get("params"))
        except VizError as error:
            raise ApiError(str(error)) from None

    def render(self, body: dict) -> dict:
        key, params = self._request(body)
        try:
            spec = registry.render(key, params)
        except VizError as error:
            raise ApiError(str(error)) from None
        warnings = []
        shown, total = params.get("n_display"), params.get("n_paths")
        if shown is not None and total is not None and shown < total:
            warnings.append(f"Partial view: {shown} of {total} simulated paths are drawn; every statistic uses all {total}.")
        part = _part_of_spec(spec)
        return self._env("viz_spec", {"spec": spec, "spec_hash": digest(spec), "spec_canonical": canonical(spec), "export_header": export_header(spec)}, part, warnings)

    def export(self, body: dict) -> dict:
        key, params = self._request(body, {"format"})
        fmt = body.get("format")
        if fmt not in ("csv", "json"):
            raise ApiError("format must be 'csv' or 'json'")
        try:
            spec = registry.render(key, params)
            content = export.to_csv(spec) if fmt == "csv" else export.to_json(spec)
        except VizError as error:
            raise ApiError(str(error)) from None
        return self._env("viz_export", {"format": fmt, "filename": f"{key}_{digest(spec)[:12]}.{fmt}", "content": content, "spec_hash": digest(spec)}, _part_of_spec(spec))

    def validate(self, body: dict) -> dict:
        only(body, {"spec"}, "/api/viz/validate")
        try:
            validate(body.get("spec"))
        except VizError as error:
            return self._env("viz_validation", {"valid": False, "reason": str(error)}, _part_of_spec(body.get("spec")))
        return self._env("viz_validation", {"valid": True, "reason": None, "spec_hash": digest(body["spec"])}, _part_of_spec(body.get("spec")))

    def prove(self, body: dict) -> dict:
        key, params = self._request(body)
        try:
            report = proof.prove(key, params)
        except VizError as error:
            raise ApiError(str(error)) from None
        return self._env("viz_proof", {"builder": key, **report, "tolerance": {"rtol": proof.RTOL, "atol": proof.ATOL}}, _part_of_class(registry.REGISTRY[key]["origin"]))

    def reproduce(self, body: dict) -> dict:
        only(body, {"spec"}, "/api/viz/reproduce")
        spec = body.get("spec")
        try:
            validate(spec)
        except VizError as error:
            return self._env("viz_reproduction", {"reproduced": False, "reasons": [f"the spec is not valid: {error}"], "differs": []}, _part_of_spec(spec))
        reasons, differs = [], []
        key, declared = spec["builder"], spec["parameters"]
        if key not in registry.REGISTRY:
            return self._env("viz_reproduction", {"reproduced": False, "reasons": [f"the builder {key!r} is not registered on this platform"], "differs": ["builder"]}, _part_of_spec(spec))
        try:
            params = registry.normalise(key, declared)
            fresh = registry.render(key, params)
        except VizError as error:
            return self._env("viz_reproduction", {"reproduced": False, "reasons": [f"the declared parameters are refused: {error}"], "differs": ["parameters"]}, _part_of_spec(spec))
        if params != declared:
            reasons.append("the echoed parameters are not the normalised request parameters")
        if spec["provenance"]["request_hash"] != registry.request_hash(key, params):
            reasons.append("provenance.request_hash is not the hash of {builder, parameters}")
        for field in sorted(set(spec) | set(fresh)):
            if canonical(spec.get(field)) != canonical(fresh.get(field)):
                differs.append(field)
        if "provenance" in differs:
            a, b = spec["provenance"], fresh["provenance"]
            if a["code_identity"] != b["code_identity"] and all(a[k] == b[k] for k in a if k != "code_identity"):
                reasons.append("the code identity differs: the spec was made by different code than this platform now runs (numbers were not necessarily edited)")
        if "provenance" in differs and not reasons:
            a, b = spec["provenance"], fresh["provenance"]
            edited = sorted(k for k in set(a) | set(b) if canonical(a.get(k)) != canonical(b.get(k)))
            reasons.append("provenance fields differ from what this platform records for the declared builder and parameters: " + ", ".join(edited) + " (a provenance field is part of the figure's identity and cannot be edited)")
        reasons += _reasons(spec, fresh, differs)
        reproduced = not differs and not reasons
        return self._env("viz_reproduction", {"reproduced": reproduced, "reasons": reasons, "differs": differs, "spec_hash": digest(spec), "recomputed_spec_hash": digest(fresh)}, _part_of_spec(fresh))


# Gate stage round 6: a SERVER-SIDE dataset resolver for the visualisation export. The datasets behind the exported figure are decided from the builder's registered ORIGIN, never from a client claim: a builder whose origin
# is a closed form, a numerical or a simulation of in-process synthetic data carries no provider rows ("simulated/fundamentals" is the registry row for simulated data, the only simulated row); any other origin
# (a dataset-driven builder), an unknown builder or an undeterminable request has no datasets, and unknown is denied.
SYNTHETIC_ORIGINS = ("synthetic_simulation", "analytical", "numerical", "simulation_recovery")


def viz_export_datasets(request) -> tuple | None:
    key = request.get("builder") if isinstance(request, dict) else None
    entry = registry.REGISTRY.get(key) if isinstance(key, str) else None
    if entry is None or entry.get("origin") not in SYNTHETIC_ORIGINS:
        return None
    return ("simulated/fundamentals",)


licence_gate.register_route_datasets("/api/viz/export", viz_export_datasets)
