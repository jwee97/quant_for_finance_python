"""Read-only pre-registration status (owner decision 4, Dec 22 2026): the prospective-holdout plan, its hash verification and the consumed-holdout classification.

``GET  /api/prereg/status``     plan status (draft / awaiting_owner_approval / frozen / consumed / aborted), the plan's headline design, the recomputed verification checks, the freeze record when one exists, the
                                consumed holdouts and the blockers (data, approval, elapsed time)
``POST /api/prereg/classify``   ``{assets: [..], start, end, purpose}``: may these assets in this period be used for that purpose? Confirmatory use of a consumed holdout is answered ``allowed: false`` with the
                                reason; retrospective and exploratory use is answered with the label it must carry (backend validation; nothing is stored)

Nothing here freezes, approves, opens or reads a holdout: the freeze is a separate, owner-run script (scripts/preregistration_freeze.py). Everything is read from ``docs/preregistration`` at request
time; source ``platform`` (repository files). No market data is read.
"""

from __future__ import annotations

import json

from ..assets import common
from ..research import prereg as pr
from ..utils.timeparse import parse_time
from .api import ApiError
from .payload import clean
from .typed import choice, items, only

PLAN_ID = "semis_prospective_holdout_v1"
MIN_YEAR, MAX_YEAR = 1990, 2100
NOTE = ("Read-only status of a pre-registration. A hash shows that files are unchanged since it was computed, not when it was computed. A draft plan is a proposal, not evidence; the holdout it describes "
        "does not exist until after the freeze, and nothing here is a result.")
STATE_LABEL = {"draft": "draft", "awaiting_owner_approval": "awaiting owner approval", "frozen": "frozen", "consumed": "consumed", "aborted": "aborted (consumed)"}


def _date(v, key: str):
    if not isinstance(v, str) or not v.strip() or len(v) > 40:
        raise ApiError(f"{key} must be a date written as text such as 2027-03-15")
    t = parse_time(v, key, ApiError)
    if not MIN_YEAR <= t.year <= MAX_YEAR:
        raise ApiError(f"{key} must be between {MIN_YEAR} and {MAX_YEAR}")
    return t


class PreregApi:
    def __init__(self, app=None, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/prereg/status": self.status}

    def post_routes(self) -> dict:
        return {"/api/prereg/classify": self.classify}

    def status(self, q: dict) -> dict:
        if q:
            raise ApiError("/api/prereg/status takes no settings")
        plan_path = pr.PREREG_DIR / f"{PLAN_ID}.plan.json"
        freeze_path = pr.PREREG_DIR / f"{PLAN_ID}.freeze.json"
        try:
            plan = pr.load_plan(plan_path)
        except pr.PreregError as exc:
            raise ApiError(f"the pre-registration plan cannot be read: {exc}") from None
        freeze = json.loads(freeze_path.read_text()) if freeze_path.exists() else None
        rep = pr.verify_plan(plan_path, freeze_path if freeze else None)
        try:
            consumed = pr.load_consumed()["holdouts"]
            consumed_ok = True
        except pr.PreregError as exc:
            consumed, consumed_ok = [], False
            rep["checks"].append({"check": "consumed classification readable", "ok": False, "detail": str(exc)})
            rep["ok"] = False
        text_path = pr.PREREG_DIR / f"{PLAN_ID}.md"
        status = plan["status"]
        blockers = []
        if not plan["universe"].get("bundled_data_supports_this", False):
            blockers.append("data: the bundled data cannot support the point-in-time semiconductor universe; a data source must be approved or supplied (data-ingestion requirement)")
        if status in ("draft", "awaiting_owner_approval"):
            blockers.append("approval: the owner has not approved the plan; it cannot be frozen")
        if status != "consumed":
            blockers.append("time: the holdout starts after the freeze and needs about 156 weekly decisions (about 3.1 years) before the final analysis")
        power = plan["power"]
        data = {"plan_id": plan["plan_id"], "version": plan["version"], "status": status, "status_label": STATE_LABEL.get(status, status), "frozen": bool(freeze), "evidence_kind": plan["evidence_kind"],
                "status_note": plan.get("status_note"), "verified": rep["ok"], "checks": rep["checks"], "freeze_record": freeze, "text_sha256": pr.sha256_hex(text_path.read_bytes()) if text_path.exists() else None,
                "plan_content_sha256": pr.sha256_canonical(pr.plan_content(plan)),
                "design": {"hypothesis": plan["hypothesis"]["statement"], "claim_rule": plan["hypothesis"]["claim_rule"], "primary_endpoints": [e["name"] for e in plan["endpoints"]["primary"]],
                           "universe_rule": plan["universe"]["rule"], "universe_minimum_names": plan["universe"]["minimum_names_to_freeze"], "subgroup": plan["subgroup"]["assets"],
                           "holdout_start_rule": plan["holdout"]["start_rule"]["note"], "holdout_length_decisions": plan["holdout"]["length_decisions"],
                           "power_note": power["result_at_T156"], "stopping": plan["stopping_rules"]["efficacy"], "consumption": plan["consumption_policy"]["on_breach"]},
                "consumed_holdouts": [{k: h[k] for k in ("holdout_id", "status", "confirmatory_use", "permitted_use", "assets", "covers_from", "covers_through", "covers_note", "required_label")} for h in consumed],
                "consumed_classification_readable": consumed_ok, "blockers": blockers, "empirical_requirement": "Blocked: S13.0.24 / S14.0.26 prospective evaluation (needs owner approval, a point-in-time data source and elapsed time)"}
        return clean(common.envelope("prereg_status", data, {"prereg": "platform"}, [], None, [NOTE]))

    def classify(self, body: dict) -> dict:
        only(body, {"assets", "start", "end", "purpose"}, "/api/prereg/classify")
        assets = items(body, "assets", 20)
        if any(isinstance(a, bool) or not isinstance(a, str) or not a.strip() or len(a) > 12 for a in assets):
            raise ApiError("assets must be non-empty tickers of at most 12 characters")
        start, end = _date(body.get("start"), "start"), _date(body.get("end"), "end")
        if end < start:
            raise ApiError("end is before start")
        purpose = choice(body, "purpose", pr.PURPOSES, None)
        try:
            res = pr.classify_use(assets, start, end, purpose)
        except pr.ConsumedHoldoutError as exc:
            res = {"consumed_overlap": [], "purpose": purpose, "required_label": None, "allowed": False, "refusal": str(exc)}
        except pr.PreregError as exc:
            raise ApiError(str(exc)) from None
        res["assets"] = sorted({a.strip().upper() for a in assets})
        res["period"] = [str(start.date()), str(end.date())]
        return clean(common.envelope("prereg_classify", res, {"prereg": "platform"}, [], None, [NOTE]))
