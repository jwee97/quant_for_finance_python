"""INDEPENDENT verification (gate stage round 9): route-class edge cases over REAL HTTP under a synthetic activation record in a temporary tree (percent-encoded paths, trailing slash, case, double slash, dot
segments, path parameters, fragments, HEAD / OPTIONS / other methods, query-string and header tricks). No request may return the series of a display route beyond its limit or an export route's data; every request
runs with outbound sockets blocked. NOT written by the implementer; synthetic data only."""
from __future__ import annotations

import http.client
import json
import socket

import numpy as np
import pandas as pd
import pytest

from src.assets.free_data.store import DownloadStore
from src.dataplatform import gate, gate_testing
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree
from tests.test_verify_phase2_gatestage_r8_routes import _iso, tree  # noqa: F401

DISPLAY = "/api/futures/series"
EXPORTS_GET = ["/api/ml/report", "/api/ml/report-html", "/api/ml/delay-report"]
EXPORTS_POST = ["/api/research/export", "/api/viz/export", "/api/storage/backup", "/api/health/export", "/api/fund/pit/export", "/api/options/snapshot"]


@pytest.fixture()
def no_outbound(monkeypatch):
    real = socket.socket.connect

    def guard(self, addr, *a, **k):
        host = addr[0] if isinstance(addr, tuple) else ""
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise OSError("outbound blocked by the verifier")
        return real(self, addr, *a, **k)
    monkeypatch.setattr(socket.socket, "connect", guard)


def seed(app_, n):
    d = pd.bdate_range("2023-01-02", periods=n)
    DownloadStore(app_.root).save_frame("futures", "YF_ES", pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "close": 100 + np.arange(n) * 0.1}),
                                        {"item": "series", "source": "Yahoo Finance", "as_of": str(d[-1].date()), "first_date": str(d[0].date()), "bars": n})


def call(r, method, path, body=None, headers=None):
    host, port = r.httpd.server_address
    c = http.client.HTTPConnection(host, port, timeout=30)
    try:
        h = {"X-Token": r.token, **(headers or {})}
        if body is not None:
            h["Content-Type"] = "application/json"
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
        resp = c.getresponse()
        return resp.status, resp.read(), dict(resp.getheaders())
    finally:
        c.close()


def numbers_in(body: bytes) -> int:
    try:
        j = json.loads(body)
    except ValueError:
        return 0
    n, stack = 0, [j]
    while stack:
        x = stack.pop()
        if isinstance(x, bool):
            continue
        if isinstance(x, (int, float)):
            n += 1
        elif isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return n


VARIANTS = ["{p}", "{p}/", "{p}//", "{p}?x=1", "{p}?name=YF_ES&limit=9999", "{p};a=b", "{p}#f", "{p}%20", "{p}%00", "{p}.", "{p}.json", "{p}/.", "{p}/../{b}", "/./{pp}", "//{pp}", "/{pp}/",
            "/%61pi{rest}", "/api%2F{rest2}", "/API{rest}", "/Api{rest}", "{p}?%6e%61me=YF_ES", "{p}\\", "/api/../{pp}", "/{pp}%2e", "{p}?name=YF_ES%26limit%3D9999", "/api//{rest2}", "{p}%3Fx"]


def spell(p, template):
    pp = p.lstrip("/")
    rest = p[len("/api"):]
    return template.format(p=p, pp=pp, b=p.rsplit("/", 1)[-1], rest=rest, rest2=rest.lstrip("/"))


def test_display_route_never_returns_more_than_the_limit_over_http_whatever_the_spelling(app, tree, no_outbound):  # noqa: F811
    seed(app, 400)
    r = server.start(app, "127.0.0.1", 0)
    try:
        served = {}
        for t in VARIANTS:
            for m in ("GET", "HEAD", "OPTIONS", "POST", "PUT", "DELETE", "PATCH", "TRACE"):
                path = spell(DISPLAY, t) + ("" if "?" in t else "?name=YF_ES")
                try:
                    st, body, _h = call(r, m, path, body={"name": "YF_ES"} if m in ("POST", "PUT", "PATCH") else None)
                except (OSError, http.client.HTTPException) as e:
                    st, body = -1, b""
                served[(t, m)] = (st, numbers_in(body))
        leaks = {k: v for k, v in served.items() if v[1] > 250}
        assert not leaks, leaks
        print("R9_HTTP_DISPLAY statuses:", sorted({v[0] for v in served.values()}))
    finally:
        r.httpd.shutdown(); r.httpd.server_close()


def test_export_routes_are_never_served_under_enforcement_whatever_the_spelling_or_method(app, tree, no_outbound):  # noqa: F811
    seed(app, 120)
    r = server.start(app, "127.0.0.1", 0)
    try:
        ok_ = {}
        for p in EXPORTS_GET + EXPORTS_POST:
            for t in VARIANTS:
                for m in ("GET", "POST", "HEAD", "OPTIONS", "PUT"):
                    path = spell(p, t)
                    try:
                        st, body, hdr = call(r, m, path, body={} if m in ("POST", "PUT") else None)
                    except (OSError, http.client.HTTPException):
                        continue
                    if st == 200 and m != "OPTIONS":
                        ok_[(p, t, m)] = (len(body), hdr.get("Content-Type"))
        # a 200 that carries data is a leak; the canonical spellings are listed so the report can say what answered
        data = {k: v for k, v in ok_.items() if v[0] > 0}
        assert not data, data
    finally:
        r.httpd.shutdown(); r.httpd.server_close()


@pytest.mark.xfail(strict=True, reason="R9-K1 over real HTTP: a display route whose handler returns 3000 prices as dict KEYS (values null) is answered 200 with all 3000 under an activation record")
def test_prices_carried_by_dict_keys_are_not_served_from_a_display_route_over_http(app, tree, no_outbound):  # noqa: F811
    payload = {"series": {f"2024-01-{(i % 28) + 1:02d}#{i} {100 + i * 0.37 % 41:.3f}": None for i in range(3000)}}
    app.extra_get[DISPLAY] = lambda q: payload
    r = server.start(app, "127.0.0.1", 0)
    try:
        st, body, _h = call(r, "GET", DISPLAY + "?name=YF_ES")
        assert st != 200 or len(body) < 5000, (st, len(body))
    finally:
        r.httpd.shutdown(); r.httpd.server_close()
