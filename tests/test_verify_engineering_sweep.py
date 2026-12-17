"""Independent route sweep (MASTER_SPEC section 21: error handling / API consistency / security): a sample of GET and POST routes of a real HTTP server probed with typed garbage that the implementer's sweep
did not send (wrong-typed values and out-of-range integers INSIDE an object body, huge numbers in queries). Known 5xx defects are pinned with strict xfail, each with a one-line reproduction."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.test_fund_api import make_app
from tests.test_webapp import _default, _fetch

PATH = re.compile(r"(/home/|/root/|/tmp/|/usr/|[A-Za-z]:\\\\Users)")
PATH_BY_DESIGN = {"/api/storage/status", "/api/storage/backups", "/api/ml/verification/status"}


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("vsweep_root"), config)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("vsweep_prices"), fetch=_fetch), default_loader=_default), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def call(running, method, path, body=None, ctype="application/json"):
    req = urllib.request.Request(running.url.rstrip("/") + path, data=body, method=method, headers={"X-Token": running.token, "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(running, path, obj):
    return call(running, "POST", path, json.dumps(obj).encode() if not isinstance(obj, bytes) else obj)


HUGE = b"9" * 400


def test_route_counts_are_what_the_audit_reports_now(live):
    running, app = live
    print("GET routes", len(app.extra_get), "POST routes", len(app.extra_post))
    assert len(app.extra_get) >= 174 and len(app.extra_post) >= 304


@pytest.mark.xfail(strict=True, reason="DEFECT: POST /api/finml/run {\"ticker\": 1} -> HTTP 500 (TypeError: 'int' object is not iterable) instead of a 400 naming the setting; found by typed-garbage sweep (the implementer's sweep sends only non-object bodies to POST routes)")
def test_finml_run_with_a_numeric_ticker_is_a_400_not_a_500(live):
    running, _ = live
    assert post(running, "/api/finml/run", {"ticker": 1})[0] == 400


@pytest.mark.xfail(strict=True, reason="DEFECT: POST /api/finml/structure {\"ticker\": 1} -> HTTP 500 (TypeError)")
def test_finml_structure_with_a_numeric_ticker_is_a_400_not_a_500(live):
    running, _ = live
    assert post(running, "/api/finml/structure", {"ticker": 1})[0] == 400


@pytest.mark.parametrize("path, key", [("/api/forecast/run", "horizon"), ("/api/rates/dynamic", "horizon"), ("/api/scenarios/run", "seed"), ("/api/scenarios/run", "n"), ("/api/scenarios/run", "horizon")])
@pytest.mark.xfail(strict=True, reason="DEFECT: an integer literal of 400 digits for a numeric setting -> HTTP 500 (OverflowError: int too large to convert to float) instead of 400; the legacy handlers do float()/int arithmetic without a range check")
def test_a_400_digit_integer_setting_is_a_400_not_a_500(live, path, key):
    running, _ = live
    assert post(running, path, b"{" + json.dumps(key).encode() + b":" + HUGE + b"}")[0] == 400


@pytest.mark.xfail(strict=True, reason="DEFECT: the shared reader typed.num does float(raw) before its range check, so a 400-digit integer in a JSON body raises OverflowError; the execution API route does not catch it -> HTTP 500 (POST /api/execsim/audit {\"signal_lag\": <400 digits>}). The replaced copy had the same flaw: latent, carried into the shared module")
def test_execsim_audit_refuses_a_400_digit_integer_with_a_400(live):
    running, _ = live
    status, body = post(running, "/api/execsim/audit", b'{"signal_lag":' + HUGE + b"}")
    assert status == 400, (status, body[:150])


@pytest.mark.parametrize("path, key", [("/api/systemic/measure", "n_boot"), ("/api/systemic/stress", "n_obs")])
def test_systemic_routes_turn_the_overflow_into_a_400(live, path, key):
    running, _ = live
    status, body = post(running, path, b"{" + json.dumps(key).encode() + b":" + HUGE + b"}")
    assert status == 400, (status, body[:150])


def test_typed_num_routes_refuse_ordinary_garbage_with_400_and_a_text_error(live):
    running, _ = live
    for path, key in (("/api/systemic/measure", "n_boot"), ("/api/systemic/stress", "n_obs"), ("/api/systemic/scenario", "rho")):
        for bad in (True, "7", None, [1], {"a": 1}, 1e999, -1e999, 2.5e30, -1):
            s, b = post(running, path, {key: bad})
            assert s == 400, (path, key, bad, s, b[:100])
            assert isinstance(json.loads(b)["error"], str)


def test_get_routes_survive_numeric_garbage_in_the_query_and_never_show_a_path(live):
    running, app = live
    routes = sorted(app.extra_get)
    sample = routes[::3]
    bad, leaks = [], []
    for path in sample:
        for q in ("?n=1e999&limit=99999999999999999999999999&horizon=-1e999&days=NaN", "?" + "&".join(f"k{i}=v" for i in range(60)), "?id=%FF%FE&ticker=" + "%E2%82%AC" * 50):
            s, b = call(running, "GET", path + q)
            text = b.decode("utf-8", "replace")
            if s >= 500:
                bad.append((path, q[:20], s, text[:100]))
            if PATH.search(text) and path not in PATH_BY_DESIGN:
                leaks.append((path, PATH.search(text).group(0)))
    print("GET sample", len(sample), "routes; 5xx:", bad)
    assert not leaks, leaks
    assert not bad, bad


def test_post_sample_with_wrong_typed_bodies_has_no_5xx_beyond_the_pinned_defects(live):
    """Every 3rd POST route (excluding job-starting ones is impossible to know, so the body is chosen to be refused by validation where validation exists): the only 5xx allowed are the known pinned ones."""
    running, app = live
    known = {"/api/finml/run", "/api/finml/structure", "/api/forecast/run", "/api/rates/dynamic", "/api/scenarios/run"}
    bodies = [{"kind": 5, "n": "x", "seed": [], "alpha": {"a": 1}, "ticker": 1, "id": 7, "tab": None, "method": ["a"], "tickers": "AAPL", "n_sims": "many", "horizon": True}, {"zz_unknown_key": 1}]
    bad = []
    for path in sorted(app.extra_post)[1::3]:
        if path in ("/api/jobs/clear",):
            continue
        for b in bodies:
            s, t = post(running, path, b)
            if s >= 500:
                bad.append((path, s, t[:100].decode("utf-8", "replace")))
    assert {p for p, _, _ in bad} <= known, bad
    # stop whatever the legacy routes accepted and started
    for jid in list(app.jobs):
        try:
            app.jobs_cancel({"id": jid})
        except Exception:      # noqa: BLE001
            pass


def test_fund_events_with_an_empty_universe_is_a_400_with_a_reason_not_a_500(tmp_path_factory):
    running = server.start(make_app(tmp_path_factory.mktemp("vsweep_fund")), "127.0.0.1", 0)
    try:
        s, b = call(running, "GET", "/api/fund/events")
        assert s in (200, 400), (s, b[:200])
        if s == 400:
            assert isinstance(json.loads(b)["error"], str) and len(json.loads(b)["error"]) > 10
        s2, b2 = call(running, "GET", "/api/fund/events?db=real")
        assert s2 < 500, (s2, b2[:200])
    finally:
        running.stop()


def test_the_research_observatory_exists_in_the_app_existence_only_it_is_not_assessed_here(live):
    """S22.0.12: the Observatory was built by another workstream. Probed for existence only (routes registered, script served, a tab in the page); its conformance is NOT assessed by this verification."""
    running, app = live
    obs_get = [p for p in app.extra_get if "observatory" in p]
    obs_post = [p for p in app.extra_post if "observatory" in p]
    assert obs_get, "no observatory GET routes"
    s, b = call(running, "GET", "/static/observatory.js")
    assert s == 200 and len(b) > 1000
    s, html = call(running, "GET", "/")
    assert s == 200 and b"observatory" in html.lower()
    print("observatory routes: GET", len(obs_get), "POST", len(obs_post))
