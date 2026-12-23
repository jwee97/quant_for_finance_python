"""The mathematical visualisation framework's endpoints (PHASE_II P31.1.01-06).

``GET  /api/viz/catalog``   the registered builders with their parameter schemas (type, range, default, step): the browser generates its controls from this and sends nothing outside it
``POST /api/viz/render``    ``{builder, params}``: build, validate and hash one viz spec (the calculation runs on the server; a change of a control is a new request)
``POST /api/viz/export``    ``{builder, params, format: csv|json}``: the same spec as a file body with the provenance header
``POST /api/viz/validate``  ``{spec}``: whether an arbitrary spec is fully labelled and valid (the fail-closed check the browser also applies); the reason when it is not
``POST /api/viz/prove``     ``{builder, params}``: the layer-1 proof: the payload against the independent recomputation (a report, not a certificate of scientific validity)

Parameters are strict: unknown keys, booleans, strings, NaN and out-of-range numbers are a 400. Nothing is stored or fetched.
"""

from __future__ import annotations

from ..assets import common
from .api import ApiError
from .payload import clean
from .typed import only
from .viz import export, proof, registry
from .viz.spec import VizError, digest, export_header, validate

NOTE = ("Mathematical visualisation. Every figure carries a declared origin class; a figure labelled synthetic_simulation was generated with the seed shown and is not market data. "
        "The proof compares numbers with an independent recomputation: it detects fabricated or mis-transformed numbers, not an invalid model.")


class VizApi:
    def __init__(self, app=None, ml=None):
        self.app = app

    def get_routes(self) -> dict:
        return {"/api/viz/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {"/api/viz/render": self.render, "/api/viz/export": self.export, "/api/viz/validate": self.validate, "/api/viz/prove": self.prove}

    @staticmethod
    def _env(kind: str, data: dict, part: str = "viz", warnings=None) -> dict:
        return clean(common.envelope(kind, data, {"viz": part}, warnings or [], None, [NOTE]))

    def catalog(self, q: dict) -> dict:
        if q:
            raise ApiError("/api/viz/catalog takes no settings")
        return self._env("viz_catalog", registry.describe(), "platform")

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
        part = "simulated" if spec["origin"]["data_source"] == "simulator" else "platform"
        return self._env("viz_spec", {"spec": spec, "spec_hash": digest(spec), "export_header": export_header(spec)}, part, warnings)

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
        return self._env("viz_export", {"format": fmt, "filename": f"{key}_{digest(spec)[:12]}.{fmt}", "content": content, "spec_hash": digest(spec)}, "simulated" if spec["origin"]["data_source"] == "simulator" else "platform")

    def validate(self, body: dict) -> dict:
        only(body, {"spec"}, "/api/viz/validate")
        try:
            validate(body.get("spec"))
        except VizError as error:
            return self._env("viz_validation", {"valid": False, "reason": str(error)}, "platform")
        return self._env("viz_validation", {"valid": True, "reason": None, "spec_hash": digest(body["spec"])}, "platform")

    def prove(self, body: dict) -> dict:
        key, params = self._request(body)
        try:
            report = proof.prove(key, params)
        except VizError as error:
            raise ApiError(str(error)) from None
        return self._env("viz_proof", {"builder": key, **report, "tolerance": {"rtol": proof.RTOL, "atol": proof.ATOL}}, "platform")
