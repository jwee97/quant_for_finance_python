"""The ONE table of what every ML / research / evidence route does with the validation status of a saved experiment it reads (S14.0.27 amended, A-001).

A route that takes a saved experiment (or a reference to one) and returns evidence, a selection, a promotion step or an operating record is listed here with exactly one rule:

* ``refuse``: the route is REFUSED when any named experiment is ``unvalidated`` (a neural network trained opted down, or derived from one), unless the request carries the JSON boolean
  ``acknowledge_unvalidated: true``; the reply then carries ``validation`` (member statuses, ``exploratory``, ``formal_evidence``) and ``validation_status`` (the WEAKEST). Applied centrally by :func:`install`.
* ``label``: a read-only view; the reply carries ``validation_status`` of the experiment (never a refusal: showing a run is not using it as evidence). Applied centrally.
* ``native``: the handler (or the library function it calls) applies the rule itself; the guard test checks that its source calls the status helper.
* ``exempt``: no saved experiment is read as evidence (a reason is recorded).

``tests/test_s14027_route_status_guard.py`` fails for a route of these prefixes that is missing from the table, so a NEW route cannot ship without a decision. The refusal and the acknowledgement flag are POLICY
controls (a request field), not an authenticated approval; see ``KNOWN_LIMITATIONS.md``.
"""
from __future__ import annotations

import functools

PREFIXES = ("/api/ml/", "/api/research/", "/api/evidence/", "/api/mllab/")            # the prefixes where EVERY route needs a decision; routes elsewhere that read the experiment store are found by the whole-table scan (see tests/test_s14027_route_status_guard.py)
ID_KEYS = ("id", "experiment", "experiment_a", "experiment_b", "experiments", "ids", "champion", "challenger")

R = lambda *keys: ("refuse", keys or ("id",))                                         # noqa: E731
L = lambda *keys: ("label", keys or ("id",))                                          # noqa: E731
N = lambda why: ("native", why)                                                       # noqa: E731
X = lambda why: ("exempt", why)                                                       # noqa: E731

ROUTES: dict[tuple[str, str], tuple] = {
    # ---- GET views of one experiment: labelled
    ("GET", "/api/ml/explain"): L(), ("GET", "/api/ml/forward"): L(), ("GET", "/api/ml/lineage"): L(), ("GET", "/api/ml/promotion-status"): L(), ("GET", "/api/ml/statistical-diagnostics"): L(),
    ("GET", "/api/ml/trading-diagnostics"): L(), ("GET", "/api/ml/governance"): L(), ("GET", "/api/ml/alpha-diagnostics"): L(), ("GET", "/api/ml/portfolio-diagnostics"): L(), ("GET", "/api/ml/delay-report"): L(),
    ("GET", "/api/ml/plan-readiness"): L(), ("GET", "/api/ml/prospective-readiness"): L(), ("GET", "/api/ml/allocation/readiness"): L(), ("GET", "/api/ml/evidence"): L(), ("GET", "/api/ml/drift"): L(),
    ("GET", "/api/ml/retraining"): L(), ("GET", "/api/ml/uncertainty-monitor"): L(), ("GET", "/api/ml/reports"): L(),
    # ---- GET views that already carry the status themselves
    ("GET", "/api/ml/experiments"): N("src.ml.visualization:leaderboard_payload"), ("GET", "/api/ml/experiment"): N("validation_status"), ("GET", "/api/ml/compare"): N("src.ml.ensembles:compare_experiments"),
    ("GET", "/api/ml/models"): N("validation_status"), ("GET", "/api/ml/report-html"): N("validation_status"), ("GET", "/api/ml/strategy/runs"): N("validation_status"),
    ("GET", "/api/ml/strategy"): N("validation_status"), ("GET", "/api/ml/strategy/decisions"): N("validation_status"), ("GET", "/api/ml/strategy/trades"): N("validation_status"),
    ("GET", "/api/ml/strategy/replay"): N("validation_status"), ("GET", "/api/ml/strategy/window"): N("validation_status"), ("GET", "/api/ml/strategy/how"): N("validation_status"),
    ("GET", "/api/research/artifact"): N("src.research.extract:ml_artifact"), ("GET", "/api/research/artifact/rerun"): X("a rerun spec of a saved study, not evidence"),
    ("GET", "/api/research/artifact/versions"): X("version list of a saved study"),
    # ---- GET: no saved experiment read as evidence
    **{("GET", p): X("catalogue / registry / policy / session metadata, no experiment evidence") for p in (
        "/api/ml/catalog", "/api/ml/feature-sets", "/api/ml/verification", "/api/ml/verification/status", "/api/ml/verification/history", "/api/ml/trials", "/api/ml/holdout", "/api/ml/null-controls",
        "/api/ml/validation-policy", "/api/ml/improvement-experiment", "/api/ml/benchmark-gate", "/api/ml/benchmark-policies", "/api/ml/allocation/catalog", "/api/ml/features", "/api/ml/advanced",
        "/api/ml/champion", "/api/ml/report", "/api/ml/selection-policy", "/api/ml/selection", "/api/research/sessions", "/api/research/session", "/api/research/compat", "/api/research/overview",
        "/api/evidence/sequential/catalog", "/api/mllab/catalog")},
    # ---- POST: refused for an unvalidated experiment unless acknowledged
    ("POST", "/api/ml/allocation/calibration"): R(), ("POST", "/api/ml/meta-label"): R(), ("POST", "/api/ml/statistical-diagnostics/run"): R(), ("POST", "/api/ml/multiseed/run"): R(),
    ("POST", "/api/ml/report/build"): R(), ("POST", "/api/ml/retraining/action"): R(),
    ("POST", "/api/evidence/sequential/series"): R("experiment"), ("POST", "/api/evidence/sequential/compare"): R("experiment_a", "experiment_b"), ("POST", "/api/evidence/sequential/risk"): R("experiment"),
    ("POST", "/api/evidence/sequential/candidates"): R("experiments"), ("POST", "/api/evidence/sequential/sprt"): R("experiment"), ("POST", "/api/evidence/sequential/decay"): R("experiment"),
    # ---- POST: the handler (or its library function) applies the rule
    ("POST", "/api/ml/rebacktest"): N("downstream_benchmark_status"), ("POST", "/api/ml/allocation/compare"): N("_downstream_label"), ("POST", "/api/ml/combine"): N("combine_experiments"),
    ("POST", "/api/ml/forward/step"): N("_downstream_label"), ("POST", "/api/ml/promote"): N("src.ml.gates:authorize_stage"), ("POST", "/api/ml/governance/version"): N("_downstream_label"),
    ("POST", "/api/ml/governance/action"): N("approve_deployment"), ("POST", "/api/ml/improvement-experiment"): N("src.ml.comparison:run"), ("POST", "/api/ml/champion/register"): N("refuse_unvalidated"),
    ("POST", "/api/ml/select"): N("acknowledge_unvalidated"), ("POST", "/api/ml/strategy/controls"): N("_downstream_label"), ("POST", "/api/research/artifact/save"): N("refuse_unvalidated"),
    ("POST", "/api/research/compare"): N("src.research.compare:issues_for"), ("POST", "/api/research/export"): N("src.research.compare:to_csv"),
    # ---- POST /api/ml/delete (R7-9): removes an experiment and returns no experiment-derived content; its status is kept, sealed, in the tombstone (Registry.delete_experiment), so a study that still holds the trial reads it by that status
    ("POST", "/api/ml/delete"): X("removes an experiment; the status it had is kept sealed in its tombstone and read by every selection / comparison over the study (validation_status.status_of_id); no experiment content is returned"),
    # ---- POST routes OUTSIDE the four prefixes that read a saved experiment's returns / report (R6-3/4/5): the guard scans the WHOLE dispatch table, not the prefixes
    **{("POST", f"/api/regimes/bayes/{n}"): R("experiment") for n in ("bocpd", "hmm", "hierarchical", "switching", "smc", "breaks", "policy")},
    ("POST", "/api/datacontracts/adapt"): L("id@source=experiment"),
    # ---- POST: formal selection procedures over recorded trial streams (R6-8): the library refuses a study with an unvalidated trial unless acknowledged, then labels every result exploratory
    ("POST", "/api/ml/selection-tests/run"): N("src.ml.selection:evaluate_study"),
    # ---- POST: no saved experiment read as evidence
    **{("POST", p): X("trains fresh from a configuration under the process gate mode, or edits session / note / group metadata") for p in (
        "/api/ml/dataset/build", "/api/ml/train", "/api/ml/search", "/api/ml/tune", "/api/ml/tune/stop", "/api/ml/verification/run", "/api/ml/evaluation-plan", "/api/ml/evaluation-plan/freeze",
        "/api/ml/evaluate", "/api/ml/null-controls/run", "/api/ml/validation-policy", "/api/ml/champion/commit", "/api/ml/champion/look", "/api/ml/features/study",
        "/api/ml/compare-strategies", "/api/ml/simulate", "/api/research/session/create", "/api/research/session/update", "/api/research/session/delete", "/api/research/session/duplicate",
        "/api/research/note/add", "/api/research/note/delete", "/api/research/group/save", "/api/research/group/delete", "/api/research/config/save", "/api/research/config/delete",
        "/api/research/artifact/delete", "/api/evidence/sequential/ledger", "/api/evidence/sequential/simulate", "/api/evidence/sequential/fdr", "/api/mllab/ablation", "/api/mllab/transfer",
        "/api/mllab/evaluation", "/api/mllab/stability", "/api/mllab/training")},
}


def _ids_of(payload, keys) -> list[str]:
    out = []
    if not isinstance(payload, dict):
        return out
    for k in keys:
        if "@" in k:                                                                     # "id@source=experiment": the key counts only when another field has that value (a route with several kinds of source)
            k, _, cond = k.partition("@")
            field, _, want = cond.partition("=")
            if payload.get(field) != want:
                continue
        v = payload.get(k)
        if isinstance(v, (list, tuple)):
            out += [str(x) for x in v if x]
        elif isinstance(v, str) and v:
            out += [x for x in v.split(",") if x] if k == "ids" else [v]
    return out


def _wrap(method: str, path: str, fn, rule: str, keys, registry_of):
    from ..benchmarks import validation_status as vs
    from .api import ApiError

    @functools.wraps(fn)
    def guarded(payload=None):
        ids = _ids_of(payload, keys)
        label = None
        if ids:
            registry = registry_of()
            if rule == "refuse":
                try:
                    label = vs.gate(registry, ids, (payload or {}).get("acknowledge_unvalidated"), path)
                except ValueError as exc:
                    raise ApiError(str(exc)) from None
            else:
                statuses = vs.statuses_of(registry, ids)
                label = {"member_status": statuses, "validation_status": vs.weakest(statuses.values()),
                         "exploratory": any(vs.rank(v) == vs.UNKNOWN_RANK for v in statuses.values()), "formal_evidence": False}
        out = fn(payload) if payload is not None else fn({})
        if label is not None and isinstance(out, dict):
            out = {**out, "validation_status": label["validation_status"], "validation": label}
        return out

    for attr in ("__self__", "strict_keys"):
        if hasattr(fn, attr):
            setattr(guarded, attr, getattr(fn, attr))
    guarded.status_rule = rule                                                         # type: ignore[attr-defined]
    return guarded


def install(app) -> None:
    """Wrap the handlers of the ``refuse`` and ``label`` rows (after the strict schemas). A listed route that is not registered is an error."""
    registry_of = lambda: app.research.ml.registry                                    # noqa: E731
    for (method, path), (rule, keys) in ROUTES.items():
        if rule not in ("refuse", "label"):
            continue
        table = app.extra_get if method == "GET" else app.extra_post
        fn = table.get(path)
        if fn is None:
            raise RuntimeError(f"status_policy names {method} {path}, which is not registered")
        table[path] = _wrap(method, path, fn, rule, keys, registry_of)
