"""Read-only experiment DAG routes (P25.01.01-03, P25.02.01): validate and preview a spec, list the node-type table.

``GET  /api/experiment/components``   the node-type table: every component with its typed ports, config schema, gate declaration (benchmark policy or library reason) and whether it can run yet
``POST /api/experiment/validate``     ``{spec: <object or JSON text>}``: the verdict of :func:`src.experiment.validate.validate_spec` (issues naming the node or key, canonical spec with defaults filled,
                                      spec hash, schedule with its parallel levels, the tier of every node); the same object ``python -m src.experiment validate`` prints

Nothing is run, stored, cached or sent: this route validates and previews. It reads no market data and touches no holdout. The verdict is a statement about a specification, not a research result.
"""

from __future__ import annotations

from ..assets import common
from ..experiment import REGISTRY, validate_spec
from ..experiment.validate import MAX_SPEC_CHARS
from .api import ApiError
from .payload import clean
from .typed import only

NOTE = ("A valid spec is a well-formed plan, not a result. Nothing was run. Tier labels are what the spec would run as: 'formal' still needs the recorded benchmark ladder at run time, "
        "'exploratory' output is UNVALIDATED and never promotable, 'library' makes no claim.")


class ExperimentApi:
    def __init__(self, app=None, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/experiment/components": self.components}

    def post_routes(self) -> dict:
        return {"/api/experiment/validate": self.validate}

    def components(self, q: dict) -> dict:
        if q:
            raise ApiError("/api/experiment/components takes no settings")
        return clean(common.envelope("experiment_components", {"components": [c.as_dict() for c in REGISTRY], "port_types": sorted({p.type for c in REGISTRY for p in (*c.inputs, *c.outputs)})},
                                     {"experiment_registry": "platform"}, [], None, [NOTE]))

    def validate(self, body: dict) -> dict:
        only(body, {"spec"}, "/api/experiment/validate")
        spec = body.get("spec")
        if isinstance(spec, str) and len(spec) > MAX_SPEC_CHARS:
            raise ApiError(f"spec text is longer than {MAX_SPEC_CHARS} characters")
        if not isinstance(spec, (dict, str)):
            raise ApiError("spec must be an object (or the JSON text of one)")
        verdict = validate_spec(spec).as_dict()
        warnings = [] if verdict["ok"] else [f"{len(verdict['issues'])} issue(s): the spec is not valid"]
        return clean(common.envelope("experiment_validation", {"verdict": verdict}, {"experiment_spec": "user_file"}, warnings, None, [NOTE]))
