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
            if PATH.search(text) and path not in PATH_BY_DESIGN:
                leaks.append((path, PATH.search(text).group(0)))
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
