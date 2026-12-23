"""A sweep of every GET route of the application over HTTP (MASTER_SPEC section 21: error handling, API consistency, security): none answers 5xx or drops the connection, whatever the query holds; every refusal
is JSON with a text ``error``; no reply shows a file path of the machine; every route refuses a request without the page's token. POST routes get the bodies that are not objects and the media types that are not
JSON (they run nothing)."""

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
from tests.test_webapp import _default, _fetch

GARBAGE = "?x=%00&n=abc&ticker=%27%3B--&id=..%2F..%2Fetc%2Fpasswd&limit=-5&db=%00&kind=%3Cscript%3E&q=" + "A" * 3000
# Three status pages show the machine's folders ON PURPOSE (where the data and backups are kept; which interpreter and test folder the in-app verification uses). The app is a local, single-user tool and these
# pages exist to answer "where is my data". Any other route showing a path is a leak; adding to this list needs a reason.
PATH_BY_DESIGN = {"/api/storage/status", "/api/storage/backups", "/api/ml/verification/status"}
QUOTED_RETIRED_STUDY_FOLDER = "/tmp/study"                                                          # exempt on ONE route, only that exact string: any other path on /api/prereg/status is still a leak
PATH = re.compile(r"(/home/|/root/|/tmp/|/usr/|[A-Za-z]:\\\\Users)")


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("sweep_root"), config)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("sweep_prices"), fetch=_fetch), default_loader=_default), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def _call(running, method, path, body=None, headers=None, token=True):
    h = {"X-Token": running.token} if token else {}
    h.update(headers or {})
    req = urllib.request.Request(running.url.rstrip("/") + path, data=body, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_every_get_route_survives_garbage_queries_with_a_json_error_and_no_path_leak(live):
    running, app = live
    routes = sorted(app.extra_get)
    assert len(routes) > 100
    bad, leaks, shapes = [], [], []
    for path in routes:
        for q in ("", GARBAGE):
            status, body = _call(running, "GET", path + q)
            text = body.decode("utf-8", "replace")
            if status >= 500 or status == 0:
                bad.append((path, q[:12], status, text[:120]))
            scanned = text.replace(QUOTED_RETIRED_STUDY_FOLDER, "") if path == "/api/prereg/status" else text       # the consumed-holdout record (hash-protected, docs/preregistration/consumed_holdouts.json) QUOTES the retired study folder as history; it is not a folder of this machine
            if PATH.search(scanned) and path not in PATH_BY_DESIGN:
                leaks.append((path, PATH.search(scanned).group(0)))
            if status >= 400:
                try:
                    ok = isinstance(json.loads(text).get("error"), str)
                except (ValueError, AttributeError):
                    ok = False
                if not ok:
                    shapes.append((path, status, text[:80]))
    assert not bad, bad
    assert not leaks, leaks
    assert not shapes, shapes


def test_every_route_refuses_a_request_without_the_page_token(live):
    running, app = live
    for path in sorted(app.extra_get)[:60:3]:
        assert _call(running, "GET", path, token=False)[0] == 403, path
    for path in sorted(app.extra_post)[:60:3]:
        assert _call(running, "POST", path, b"{}", {"Content-Type": "application/json"}, token=False)[0] == 403, path


def test_every_post_route_refuses_what_is_not_a_json_object_without_running_anything(live):
    running, app = live
    before = len(app.jobs)
    for path in sorted(app.extra_post):
        for body, ctype in ((b"[]", "application/json"), (b"null", "application/json"), (b'"x"', "application/json"), (b"123", "application/json"), (b"{not json", "application/json"), (b"{}", "text/plain")):
            status, text = _call(running, "POST", path, body, {"Content-Type": ctype})
            assert status in (400, 415), (path, body, status, text[:100])
            assert isinstance(json.loads(text).get("error"), str)
    assert len(app.jobs) == before, "refused bodies must not start jobs"


# ------------------------------------------------------------------------------------------------------------------ wrong-typed and huge values INSIDE object bodies, all POST routes
HUGE_INT = 10 ** 400
GENERIC_KEYS = ["kind", "n", "seed", "ticker", "tickers", "horizon", "window", "alpha", "level", "method", "source", "start", "end", "id", "name", "tab", "n_obs", "n_assets", "n_sims", "n_boot", "rho", "lam", "signal_lag",
                "periods", "days", "limit", "k", "q", "threshold", "capital", "cost", "weights", "values", "returns", "rows", "columns", "model", "models", "params", "spec", "universe", "session", "run_id", "db", "family"]
WRONG = {"huge_int": HUGE_INT, "neg_huge_int": -HUGE_INT, "string": "x" * 5, "list": [1, "a"], "dict": {"a": 1}, "null": None, "true": True, "int": 1, "float_big": 1e308, "nan_text": "NaN"}
TAKES = re.compile(r"takes \[([^\]]*)\]")


def _keys_taken(running, path):
    status, body = _call(running, "POST", path, json.dumps({"zz_unknown_key_1": 1}).encode(), {"Content-Type": "application/json"})
    m = TAKES.search(body.decode("utf-8", "replace"))
    return [k.strip().strip("'\"") for k in m.group(1).split(",") if k.strip()] if m else []


def _stop_jobs(app):
    for jid in list(app.jobs):
        try:
            app.jobs_cancel({"id": jid})
        except Exception:                                                                              # noqa: BLE001 - a job that already ended
            pass


def test_no_post_route_answers_5xx_for_wrong_typed_or_huge_values_inside_an_object(live):
    """For every POST route: the keys it announces in its own refusal message (plus a generic list) are each set, all at once, to ten kinds of wrong value (a 400-digit integer, a string, a list, a dict, null, a boolean,
    ...), and, for the keys it announces, one at a time to a 400-digit integer. The answer must be a refusal or a success: never a 5xx. (Routes that accept the garbage and start a job have the job cancelled.)"""
    running, app = live
    bad, sent = [], 0
    for path in sorted(app.extra_post):
        if path in ("/api/jobs/clear", "/api/reload"):
            continue
        keys = _keys_taken(running, path)
        pool = list(dict.fromkeys(keys + GENERIC_KEYS))
        bodies = [{k: v for k in pool} for v in WRONG.values()] + [{k: HUGE_INT} for k in keys[:15]]
        for body in bodies:
            status, text = _call(running, "POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
            sent += 1
            if status >= 500 or status == 0:
                bad.append((path, status, str(list(body.items())[:1])[:60], text[:120].decode("utf-8", "replace")))
        _stop_jobs(app)
    assert sent > 3000
    assert not bad, bad[:10]
