"""The Research Observatory's endpoints over real HTTP: validated requests (strict JSON typing: booleans, strings, null, NaN and infinity are refused with 400, never 500), results that come from the
registry and the repository's tests, caps checked before any work, garbage fuzz that never crashes, and replies that are strict JSON."""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch

P = "/api/observatory/"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("obsapi_root"), config)
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("obsapi_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    running.app = app
    yield running
    running.stop()


def _strict(raw: bytes):
    def refuse(token):
        raise AssertionError(f"non-JSON number {token} in a reply")
    return json.loads(raw, parse_constant=refuse)


def call(live, path, body=None, raw=None, token=True):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"X-Token": live.token} if token else {}
    if data is not None:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(live.url.rstrip("/") + path, data=data, headers=h, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, _strict(r.read())
    except urllib.error.HTTPError as e:
        return e.code, _strict(e.read())


@pytest.fixture(scope="module")
def ready(live):
    api = live.app.extra_get[P + "catalog"].__self__
    assert api._ready(block=True)
    return api


def test_the_catalogue_lists_the_filters_the_twenty_fields_and_how_labels_are_derived(live):
    status, cat = call(live, P + "catalog")
    assert status == 200 and cat["source"] == "platform" and len(cat["fields"]) == 20 and cat["not_recorded_text"] == "NOT RECORDED"
    assert cat["facets"]["total"] >= 240 and "abstract_only" in cat["facets"]["reading_depth"] and "rule-based" in cat["definitions"]["labelled_by"]
    assert call(live, P + "catalog?x=1")[0] == 400


def test_get_and_post_searches_agree_and_return_summaries_with_provenance(live):
    s1, a = call(live, P + "papers?q=hawkes&limit=5&sort=year&order=desc")
    s2, b = call(live, P + "papers", {"q": "hawkes", "limit": 5, "sort": "year", "order": "desc"})
    assert s1 == s2 == 200 and a["rows"] == b["rows"] and a["total"] == b["total"] >= 5 and a["source"] == "platform"
    assert all({"id", "reference", "reading_depth", "maturity", "recorded_fields", "tracker_rows"} <= set(r) for r in a["rows"])
    assert call(live, P + "papers?section=20")[1]["total"] == 4
    assert call(live, P + "papers?has_tests=false&limit=200")[1]["total"] == len(call(live, P + "coverage")[1]["records_without_tests"])
    assert call(live, P + "papers", {})[1]["limit"] == 50


def test_a_record_has_every_field_a_source_line_and_not_recorded_where_the_registry_is_silent(live):
    status, out = call(live, P + "paper?id=RH8")
    rec = out["record"]
    assert status == 200 and list(rec["fields"]) == [f["key"] for f in out["fields_in_order"]] and len(rec["fields"]) == 20
    assert rec["fields"]["original_sample_period"] == {"status": "not_recorded", "value": None, "source": None, "note": None}
    assert rec["fields"]["bibliographic_information"]["source"].startswith("RESEARCH_REGISTRY.md line")
    assert call(live, P + "paper?id=OB2")[1]["record"]["fields"]["original_benchmark"]["status"] == "recorded"
    for bad in ("", "r9", "R9;", "ZZZ999", "R" * 50, "../etc"):
        assert call(live, P + "paper?id=" + urllib.parse.quote(bad))[0] == 400, bad
    assert call(live, P + "paper")[0] == 400 and call(live, P + "paper?id=R9&x=1")[0] == 400


def test_strict_json_typing_refuses_the_wrong_type_with_a_400_never_a_500(live):
    bad = [{"limit": True}, {"limit": False}, {"limit": None}, {"limit": "5"}, {"limit": 5.5}, {"limit": 5.0}, {"limit": [5]}, {"limit": {}}, {"offset": True}, {"offset": -1}, {"section": True}, {"section": None}, {"section": "8"},
           {"q": None}, {"q": 5}, {"q": ["a"]}, {"q": True}, {"q": "x" * 201}, {"q": "a\u0000b"}, {"reading_depth": None}, {"reading_depth": True}, {"reading_depth": "nope"}, {"maturity": 1}, {"topic": "invented topic"},
           {"has_tests": 1}, {"has_tests": "true"}, {"has_tests": None}, {"has_implementation": "yes"}, {"sort": None}, {"sort": ["id"]}, {"order": "up"}, {"mystery": 1}, {"limit": 201}, {"limit": 0}, {"limit": 10 ** 12}, {"offset": 10 ** 12}]
    for body in bad:
        status, out = call(live, P + "papers", body)
        assert status == 400 and "error" in out, (body, status, out)
    for raw in (b'{"limit": NaN}', b'{"limit": Infinity}', b'{"limit": -Infinity}', b'{"q": NaN}', b'[1, 2]', b'"text"', b'null', b'{bad', b'{"limit": 1e999}'):
        assert call(live, P + "papers", raw=raw)[0] == 400, raw


def test_query_string_garbage_never_crashes_and_unknown_settings_are_named(live):
    status, out = call(live, P + "papers?mystery=1")
    assert status == 400 and "mystery" in out["error"]
    rnd = random.Random(7)
    keys = ["q", "limit", "offset", "section", "sort", "order", "topic", "reading_depth", "has_tests", "maturity", "id", "name", "x"]
    vals = ["", "0", "-1", "1e9", "NaN", "inf", "true", "false", "null", "%00", "%ff%fe", "a" * 300, "id", "year", "asc", "desc", "999999999999999999999", "5.5", "☃", "' OR 1=1 --", "<script>", "../../x"]
    for _ in range(250):
        path = rnd.choice(["papers", "paper", "coverage", "catalog", "verification", "verification/family"])
        q = "&".join(f"{urllib.parse.quote(rnd.choice(keys))}={urllib.parse.quote(rnd.choice(vals), safe='%')}" for _ in range(rnd.randint(0, 4)))
        status, out = call(live, P + path + ("?" + q if q else ""))
        assert status in (200, 400), (path, q, status, out)
    assert call(live, P + "papers?" + "&".join(f"k{i}=1" for i in range(60)))[0] == 400            # too many query fields


def test_caps_are_checked_before_any_work_and_a_long_query_is_refused_quickly(live):
    t0 = time.time()
    assert call(live, P + "papers", {"q": "x" * 5000})[0] == 400 and call(live, P + "papers", {"limit": 10 ** 9})[0] == 400
    assert time.time() - t0 < 2.0
    status, out = call(live, P + "papers", {"limit": 200})
    assert status == 200 and len(out["rows"]) == 200 and out["limit"] == 200


def test_coverage_lists_the_specifications_topics_and_authors_and_the_honest_counts(live):
    status, c = call(live, P + "coverage")
    assert status == 200 and len(c["priority"]) == 12 and len(c["foundational"]) == 12 and c["priority_missing"] == [] and c["foundational_missing"] == []
    assert c["reading_depth"].get("read_in_full", 0) == 0 and c["replication_status"].get("replicated", 0) == 0
    f = {x["field"]: x for x in c["field_coverage"]}
    assert f["original_sample_period"]["recorded"] == 2 and f["original_reported_results"]["recorded"] == 3 and f["transaction_cost_assumptions"]["recorded"] == 1 and f["bibliographic_information"]["not_recorded"] == 0


def test_verification_starts_a_background_scan_then_serves_the_matrix_with_its_measured_precision(live, ready):
    status, v = call(live, P + "verification")
    assert status == 200 and v["state"] == "ready" and v["source"] == "platform" and v["totals"]["tests_scanned"] > 10000
    assert len(v["categories"]) == 15 and all(len(f["categories"]) == 15 for f in v["families"]) and "module_tests" not in v["families"][0]
    mp = v["measured_precision"]
    assert mp["categories"]["judged"] == 60 and 0.7 <= mp["categories"]["precision"] <= 0.9 and mp["category_recall"]["tests"] == 30
    assert "adequacy" in v["reading"] and v["baseline"]["totals"]["tests_scanned"] > 10000
    status, d = call(live, P + "verification/family?name=derivatives")
    assert status == 200 and d["family_detail"]["family"] == "derivatives" and d["family_detail"]["examples"]["analytical_benchmarks"]
    for name in ("", "no_such", "a b", "x" * 80, "../src", "None"):
        assert call(live, P + "verification/family?name=" + urllib.parse.quote(name))[0] == 400, name


def test_the_first_verification_request_does_not_block_on_the_scan(tmp_path):
    from src.research import verification_coverage as vc
    from src.webapp.observatory_api import ObservatoryApi

    api = ObservatoryApi(None, None)
    vc._scan.cache_clear()
    t0 = time.time()
    first = api.verification({})
    assert time.time() - t0 < 3.0 and first["state"] == "computing" and first["retry_after_seconds"] == 2
    deadline = time.time() + 240
    while api._job["state"] == "computing" and time.time() < deadline:
        time.sleep(0.5)
    assert api.verification({})["state"] == "ready"
    api2 = ObservatoryApi(None, None)
    assert api2.verification({})["state"] == "ready"                                                       # a second instance finds the scan cached by file signature


def test_a_scan_that_fails_is_reported_not_swallowed(monkeypatch):
    from src.research import verification_coverage as vc
    from src.webapp.observatory_api import ObservatoryApi

    api = ObservatoryApi(None, None)
    monkeypatch.setattr(vc, "_signature", lambda: ("fresh-signature",))
    monkeypatch.setattr(vc, "scan", lambda: (_ for _ in ()).throw(RuntimeError("disk on fire")))
    assert api._ready(block=True) is False
    out = api.verification({})
    assert out["state"] == "error" and "disk on fire" in out["error"]


def test_the_routes_need_the_session_token(live):
    assert call(live, P + "catalog", token=False)[0] == 403 and call(live, P + "papers", {"q": "a"}, token=False)[0] == 403


def test_a_computing_reply_carries_progress_and_a_failed_scan_is_retried_after_a_pause(monkeypatch):
    import threading

    from src.research import verification_coverage as vc
    from src.webapp.observatory_api import ObservatoryApi

    gate = threading.Event()
    calls = []

    def slow_scan():
        calls.append(1)
        vc.PROGRESS.update({"state": "scanning", "files_done": 5, "files_total": 10, "tests_found": 50})
        gate.wait(10)
        if len(calls) == 1:
            raise RuntimeError("transient")

    api = ObservatoryApi(None, None)
    monkeypatch.setattr(vc, "_signature", lambda: ("sig-progress",))
    monkeypatch.setattr(vc, "is_cached", lambda: False)
    monkeypatch.setattr(vc, "scan", slow_scan)
    first = api.verification({})
    assert first["state"] == "computing"
    deadline = time.time() + 5
    while not calls and time.time() < deadline:
        time.sleep(0.05)
    mid = api.verification({})
    assert mid["state"] == "computing" and mid["progress"]["files_done"] == 5 and mid["progress"]["files_total"] == 10 and mid["progress"]["share"] == 0.5 and "started" not in mid["progress"]
    gate.set()
    while api._job["state"] == "computing" and time.time() < deadline + 10:
        time.sleep(0.05)
    failed = api.verification({})
    assert failed["state"] == "error" and "transient" in failed["error"] and len(calls) == 1
    assert api.verification({})["state"] == "error" and len(calls) == 1                         # inside the pause: no new scan on every poll
    api._job["retry_at"] = time.time() - 1                                                      # the pause is over
    api.verification({})
    while api._job["state"] == "computing" and time.time() < deadline + 20:
        time.sleep(0.05)
    assert len(calls) == 2 and api._job["state"] == "ready"
