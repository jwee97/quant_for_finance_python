"""The read-only pre-registration route (src/webapp/prereg_api.py): status, verification, consumed classification and backend validation. Reads repository files only."""
from __future__ import annotations

import json

import pytest

from src.webapp.api import ApiError
from src.webapp.prereg_api import PreregApi
from src.research import prereg as pr

API = PreregApi()


def test_status_reports_an_unfrozen_awaiting_plan_with_verified_checks_and_blockers():
    r = API.status({})
    assert r["status"] == "awaiting_owner_approval" and r["status_label"] == "awaiting owner approval" and r["frozen"] is False and r["freeze_record"] is None
    assert r["verified"] is True and all(c["ok"] for c in r["checks"])
    assert r["evidence_kind"] == "prospective" and r["source"] == "platform"
    assert any(b.startswith("data:") for b in r["blockers"]) and any(b.startswith("approval:") for b in r["blockers"]) and any(b.startswith("time:") for b in r["blockers"])
    assert "Blocked" in r["empirical_requirement"]
    c = r["consumed_holdouts"][0]
    assert c["status"] == "consumed" and c["confirmatory_use"] == "forbidden" and set(c["assets"]) == {"NVDA", "MU"}
    assert r["design"]["subgroup"] == ["NVDA", "MU"] and r["design"]["holdout_length_decisions"] == 156
    json.dumps(r)                                                                                   # serialisable, no NaN


def test_status_takes_no_settings():
    with pytest.raises(ApiError):
        API.status({"x": "1"})


def test_status_shows_a_failing_verification_when_the_classification_is_missing(monkeypatch):
    def boom(path=pr.CONSUMED_PATH):
        raise pr.PreregError("gone")
    monkeypatch.setattr(pr, "load_consumed", boom)
    r = API.status({})
    assert r["verified"] is False and r["consumed_classification_readable"] is False


def test_classify_refuses_confirmatory_use_of_the_consumed_holdout_and_labels_retrospective_use():
    ok = lambda **kw: API.classify({"assets": ["NVDA", "MU"], "start": "2020-01-02", "end": "2021-12-31", **kw})
    r = ok(purpose="confirmatory")
    assert r["allowed"] is False and "permanently consumed" in r["refusal"]
    r = ok(purpose="prospective_confirmatory")
    assert r["allowed"] is False
    r = ok(purpose="retrospective")
    assert r["allowed"] is True and "not confirmatory evidence" in r["required_label"] and r["consumed_overlap"] == ["nvda_mu_allocation_study_v1"]
    r = API.classify({"assets": ["AMD"], "start": "2020-01-02", "end": "2021-12-31", "purpose": "confirmatory"})
    assert r["allowed"] is True and r["required_label"] is None
    r = API.classify({"assets": ["nvda"], "start": "2027-06-01", "end": "2028-06-01", "purpose": "confirmatory"})
    assert r["allowed"] is True and r["assets"] == ["NVDA"]


@pytest.mark.parametrize("body", [
    {}, {"assets": ["NVDA"], "start": "2020-01-01", "end": "2021-01-01"},                                                  # purpose missing
    {"assets": ["NVDA"], "start": "2020-01-01", "end": "2021-01-01", "purpose": "final"},
    {"assets": ["NVDA"], "start": "2020-01-01", "end": "2021-01-01", "purpose": True},
    {"assets": [], "start": "2020-01-01", "end": "2021-01-01", "purpose": "exploratory"},
    {"assets": "NVDA", "start": "2020-01-01", "end": "2021-01-01", "purpose": "exploratory"},
    {"assets": [True], "start": "2020-01-01", "end": "2021-01-01", "purpose": "exploratory"},
    {"assets": [""], "start": "2020-01-01", "end": "2021-01-01", "purpose": "exploratory"},
    {"assets": ["NVDA"], "start": 20200101, "end": "2021-01-01", "purpose": "exploratory"},
    {"assets": ["NVDA"], "start": "today", "end": "2021-01-01", "purpose": "exploratory"},
    {"assets": ["NVDA"], "start": "2020-01-01", "end": None, "purpose": "exploratory"},
    {"assets": ["NVDA"], "start": "2022-01-01", "end": "2021-01-01", "purpose": "exploratory"},
    {"assets": ["NVDA"], "start": "1800-01-01", "end": "2021-01-01", "purpose": "exploratory"},
    {"assets": ["NVDA"], "start": "2020-01-01", "end": "2021-01-01", "purpose": "exploratory", "extra": 1},
    {"assets": ["X"] * 21, "start": "2020-01-01", "end": "2021-01-01", "purpose": "exploratory"},
])
def test_classify_validates_its_body(body):
    with pytest.raises(ApiError):
        API.classify(body)


def test_the_routes_are_registered_on_the_app():
    routes = API.get_routes(), API.post_routes()
    assert "/api/prereg/status" in routes[0] and "/api/prereg/classify" in routes[1]
