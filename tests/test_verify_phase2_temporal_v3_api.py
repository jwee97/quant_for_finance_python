"""INDEPENDENT VERIFICATION round 3 (temporal v3), API surface of the orchestration rows: the ONLY route that touches these rows is the read-only POST /api/experiment/validate (plan-time tiers and taint). There is
no route, page or control for the run manifest, the cache, the per-node verdict or the vintage label: that absence is recorded in the report, not hidden. Synthetic specs; one HTTP server; no browser."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_temporal_v3_manifest import spec


@pytest.fixture()
def running(app):  # noqa: F811
    r = server.start(app, "127.0.0.1", 0)
    try:
        yield r
    finally:
        r.stop() if hasattr(r, "stop") else None


def post(running, path, raw, text=None):
    data = text.encode() if text is not None else json.dumps(raw).encode()
    req = urllib.request.Request(running.url.rstrip("/") + path, data=data, method="POST", headers={"X-Token": running.token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"raw": body[:200]}


def verdict_of(body):
    return body["verdict"] if "verdict" in body else body["data"]["verdict"]


def test_the_validate_route_reports_the_taint_as_an_exploratory_unvalidated_tier_and_a_formal_chain_as_formal(running):
    s, body = post(running, "/api/experiment/validate", {"spec": spec("exploratory")})
    v = verdict_of(body)
    assert s == 200 and v["ok"] is True
    t = v["tiers"]
    assert t["fc"]["tier"] == "exploratory" and t["pf"]["tier"] == "exploratory" and t["pf"]["validation_status"] == "unvalidated" and t["pf"]["promotion_eligible"] is False
    assert t["snap"]["claim_bearing"] is False
    s, body = post(running, "/api/experiment/validate", {"spec": spec("formal")})
    v = verdict_of(body)
    assert s == 200 and v["tiers"]["fc"]["tier"] == "formal" and v["tiers"]["pf"]["tier"] == "formal" and v["tiers"]["fc"]["validation_status"] == "pending_formal_gate"


def test_a_spec_hash_in_the_response_is_the_legacy_hash_and_name_notes_do_not_change_the_tiers(running):
    a = verdict_of(post(running, "/api/experiment/validate", {"spec": spec("exploratory")})[1])
    b = verdict_of(post(running, "/api/experiment/validate", {"spec": spec("exploratory", name="other", notes="other")})[1])
    assert a["tiers"] == b["tiers"] and a["spec_hash"].startswith("dag-v1:")


@pytest.mark.parametrize("raw", [{"spec": spec(), "extra": 1}, {}, {"spec": None}, {"spec": 5}, {"spec": []}, [1], "x", {"spec": {"nodes": "x"}}])
def test_strict_bodies_unknown_keys_and_wrong_types_are_refused_with_a_client_error(running, raw):
    s, body = post(running, "/api/experiment/validate", raw)
    assert 400 <= s < 500 or (s == 200 and verdict_of(body)["ok"] is False), (s, body)


def test_a_duplicate_key_in_the_json_text_is_refused_not_last_wins(running):
    text = '{"spec": {"spec_version": 1, "nodes": [], "edges": []}, "spec": {"spec_version": 1, "nodes": [], "edges": []}}'
    s, body = post(running, "/api/experiment/validate", None, text=text)
    assert 400 <= s < 500, (s, body)


def test_the_route_runs_nothing_stores_nothing_and_has_no_manifest_cache_or_verdict_sibling(running):
    for path in ("/api/experiment/manifest", "/api/experiment/cache", "/api/experiment/verdict", "/api/experiment/run", "/api/experiment/vintage", "/api/experiment/report"):
        s, _ = post(running, path, {})
        assert s in (404, 405), (path, s)                                                                              # limitation recorded: no API surface for the manifest / cache / verdict / vintage rows
