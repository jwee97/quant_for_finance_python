"""Wave 1d: the server-wide duplicate-key refusal (a CLASS change in src/webapp/server.py::_body) probed on EVERY POST route: a duplicated key is a 400 before any handler runs, a legitimate body is never refused for that reason,
and the message carries nothing but the offending key. Synthetic fixtures; loopback server; no network."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from src.webapp import server
from tests.test_data_health import app  # noqa: F401

NO_BODY_ROUTES = {"/api/reload", "/api/trials/reset"}           # these two never read a body: a duplicate-key body is ignored, as any body is


def routes_of(app):
    fixed = ["/api/tickers", "/api/backtest", "/api/formula", "/api/requirements", "/api/source/test", "/api/exec", "/api/cash"]
    return sorted(set(fixed) | set(app.extra_post))


@pytest.fixture()
def running(app):  # noqa: F811
    r = server.start(app, "127.0.0.1", 0)
    try:
        yield app, r
    finally:
        r.stop()


def post(r, path, raw: bytes, ct="application/json"):
    req = urllib.request.Request(r.url.rstrip("/") + path, data=raw, method="POST", headers={"X-Token": r.token, "Content-Type": ct})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_every_post_route_refuses_a_duplicated_key_with_400_before_the_handler(running):
    app, r = running
    routes = routes_of(app)
    assert len(routes) >= 300
    wrong = []
    for path in routes:
        if path in NO_BODY_ROUTES:
            continue
        for raw in (b'{"a":1,"a":2}', b'{"outer":{"p":1,"p":2}}', b'{"a":1,"\\u0061":2}', b'{"x":[{"k":1,"k":2}]}'):
            status, text = post(r, path, raw)
            if status != 400 or "repeats the key" not in text:
                wrong.append((path, raw, status, text[:80]))
    assert not wrong, wrong[:5]


def test_the_two_routes_that_read_no_body_ignore_a_duplicate_key_body(running):
    app, r = running
    for path in NO_BODY_ROUTES:
        assert post(r, path, b'{"a":1,"a":2}')[0] == 200


def test_legitimate_bodies_are_never_refused_for_a_duplicate_key(running):
    """Different nesting levels and different-case keys are legal; every route answers with its own verdict (400 validation / 200), never the duplicate message, never a 5xx."""
    app, r = running
    legit = json.dumps({"__w1d__": 1, "nested": {"x": 1, "X": 2, "a": {"x": 3}}, "list": [{"a": 1}, {"a": 2}], "a": 1}).encode()
    seen = {}
    for path in routes_of(app):
        if path in NO_BODY_ROUTES:
            continue
        status, text = post(r, path, legit)
        seen[path] = status
        assert "repeats the key" not in text, path
        assert status < 500, (path, status, text[:100])
    assert 200 in seen.values() and 400 in seen.values()


def test_error_text_reveals_only_the_key_and_no_path(running):
    app, r = running
    status, text = post(r, "/api/tickers", b'{"a":1,"a":2}')
    assert status == 400 and json.loads(text) == {"error": "the request body repeats the key 'a': a JSON object names each key once"}
    for token in ("/home", "/tmp", "/var", "Traceback", ".py", str(app.root)):
        assert token not in text


def test_other_malformed_bodies_keep_their_old_verdicts(running):
    app, r = running
    assert post(r, "/api/tickers", b'{"a":1,"a":2')[0] == 400
    assert "not valid JSON" in post(r, "/api/tickers", b'{"a":1,')[1]
    assert "JSON object" in post(r, "/api/tickers", b"[1, 2]")[1]
    assert post(r, "/api/tickers", b"", ct="text/plain")[0] == 415
    assert post(r, "/api/tickers", b"[" * 100000)[0] == 400
    assert post(r, "/api/tickers", b" " * 250000)[0] == 413
    # empty body is {} as before
    assert post(r, "/api/tickers", b"")[0] in (200, 400)
    assert "repeats" not in post(r, "/api/tickers", b"")[1]


def test_the_empty_string_key_and_unicode_equivalent_spellings(running):
    app, r = running
    assert "repeats the key ''" in post(r, "/api/tickers", b'{"":1,"":2}')[1]
    # different code point sequences (NFC vs NFD) are different keys: not refused as duplicates (JSON compares code points)
    assert "repeats" not in post(r, "/api/tickers", '{"\u00e9":1,"e\u0301":2}'.encode())[1]
