"""The benchmark / validation label of a pipeline run (S14.0.27 amended, A-001): what the platform may say about a run that contains a gated (neural) forecaster.

A forecast panel carries ``panel.validation`` (set by ``mllab.gate.guard_data`` / the factor MLP's guard) when its model has a benchmark policy: ``validation_status`` is ``unvalidated`` (trained opted down, no ladder),
``benchmark_recorded`` (a ladder RECORD exists, the network was not compared with it), or a policy verdict (``benchmark_passed`` / ``benchmark_failed`` / ``benchmark_incomplete``). A run's label is the WEAKEST status of its gated
models; a run with no gated model is ``no_gated_model`` (the policy does not apply); a stored run written before this label existed is ``unknown/legacy`` (never reinterpreted as validated).
"""
from __future__ import annotations

from typing import Any

UNVALIDATED = "unvalidated"
NO_GATED_MODEL = "no_gated_model"
LEGACY = "unknown/legacy"
PASSED = "benchmark_passed"
ORDER = (UNVALIDATED, "benchmark_failed", "benchmark_incomplete", "benchmark_recorded", PASSED)        # weakest first; an unknown status ranks below every known one


def _rank(status: Any) -> int:
    return ORDER.index(status) if status in ORDER else -1


def label_from_panels(panels: dict | None) -> dict:
    """The label of a run from its per-model forecast panels (``PipelineResult.model_forecasts``)."""
    gated = {}
    for name, panel in (panels or {}).items():
        v = getattr(panel, "validation", None)
        if isinstance(v, dict):
            gated[str(name)] = str(v.get("validation_status") or UNVALIDATED)
        elif v is not None:
            gated[str(name)] = UNVALIDATED                                                       # a malformed label is the weakest label (fail closed)
    if not gated:
        return {"validation_status": NO_GATED_MODEL, "gated_models": {}, "promotion_eligible": None,
                "label": "no gated (neural) forecaster in this run: no benchmark policy applies"}
    weakest = min(gated.values(), key=_rank)
    ok = weakest == PASSED
    text = ("UNVALIDATED: a neural forecaster in this run was trained opted down (explicit flag / exploratory), without a benchmark ladder; the result must not be treated as validated, promoted or used as strategy evidence" if weakest == UNVALIDATED
            else f"benchmark status {weakest!r} (weakest of the gated models): " + ("eligible for the promotion gates" if ok else "NOT promotion eligible (a ladder record exists or the benchmark was not passed; the network was not shown to beat it)"))
    return {"validation_status": weakest, "gated_models": gated, "promotion_eligible": ok, "label": text}


def label_of(result: Any) -> dict:
    return label_from_panels(getattr(result, "model_forecasts", None))
