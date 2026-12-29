"""INDEPENDENT verification (gate stage round 7): hostile HTTP attacks on the route guards under a SYNTHETIC activation record in a temporary root (``gate_testing.use_root``), the runtime default-deny, resolvers and the
class-versus-payload comparison. NOT written by the implementer. Nothing is written to config/ of the repository. Strict ``xfail`` pins are real defects and fail under ``--runxfail`` for the stated reason."""
from __future__ import annotations

import base64
import http.client
import json
import socket
import threading
import zipfile
import io
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, gate_testing, registry, route_classes
from src.webapp import dataplatform_api, server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r5_enforce import Client, make_activated_tree

DERIVED_YES = "simulated/fundamentals"
BK = "quant-lab-backup-20200101-000000.zip"


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()
    saved = dict(gate._ROUTE_DATASETS)
    yield
    gate._ROUTE_DATASETS.clear(); gate._ROUTE_DATASETS.update(saved)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()


@pytest.fixture()
def tree(tmp_path):
    make_activated_tree(tmp_path)
    with gate_testing.use_root(tmp_path):
        yield tmp_path


@pytest.fixture()
def live(app, tree):  # noqa: F811
    r = server.start(app, "127.0.0.1", 0)
    try:
        yield Client(r), app, r
    finally:
        r.stop()


def refused(st, body) -> bool:
    try:
        return st == 403 and json.loads(body).get("code") == "licence_refused"
    except ValueError:
        return False


def raw(host, port, request: bytes):
    s = socket.create_connection((host, port), timeout=20)
    s.sendall(request)
    s.settimeout(5)
    data = b""
    try:
        while True:
            b = s.recv(65536)
            if not b:
                break
            data += b
            if b"\r\n\r\n" in data:
                head, _, rest = data.partition(b"\r\n\r\n")
                cl = [int(x.split(b":")[1]) for x in head.split(b"\r\n") if x.lower().startswith(b"content-length")]
                if (cl and len(rest) >= cl[0]) or head.startswith(b"HTTP/1.0 501") or head.startswith(b"HTTP/1.0 404"):
                    break
    except OSError:
        pass
    s.close()
    try:
        return int(data.split(b" ")[1]), data
    except (IndexError, ValueError):
        return 0, data


def _seed_backup(a):
    d = a.root / "data" / "user" / "backups"
    d.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("probe.csv", "a,b\n1,2\n3,4\n")
    (d / BK).write_bytes(buf.getvalue())


def _leaks(status, body) -> bool:
    return status == 200 and (b"zip_base64" in body or b"UEsDB" in body)


# ------------------------------------------------------------------------------------------------------------ path tricks
PATHS = ["/api/storage/backup-download?name=" + BK, "/API/storage/backup-download?name=" + BK, "/api/storage/backup-download/?name=" + BK, "//api/storage/backup-download?name=" + BK,
         "/api/storage/./backup-download?name=" + BK, "/api/storage/%2e/backup-download?name=" + BK, "/api/storage/backup%2ddownload?name=" + BK, "/api/storage/backup-download%00?name=" + BK,
         "/api/storage/backup-download;x=1?name=" + BK, "/api/storage/backup-download#x?name=" + BK, "/api/storage//backup-download?name=" + BK, "/api/storage/backup-download.?name=" + BK,
         "/api/storage/backup-\u0064ownload?name=" + BK, "/api/storage/backup-download?name=" + BK + "&name=" + BK, "/api/storage/backup-download?name=%2e%2e%2f" + BK]


@pytest.mark.parametrize("path", PATHS)
def test_no_spelling_of_the_backup_download_route_serves_the_zip_under_enforcement(live, path):
    c, a, r = live
    _seed_backup(a)
    host, port = r.httpd.server_address
    req = f"GET {path.split('#')[0]} HTTP/1.1\r\nHost: x\r\nX-Token: {r.token}\r\nConnection: close\r\n\r\n".encode("latin-1", "ignore")
    st, data = raw(host, port, req)
    assert not _leaks(st, data), (path, st)


@pytest.mark.parametrize("method", ["HEAD", "OPTIONS", "PUT", "DELETE", "PATCH", "TRACE"])
@pytest.mark.parametrize("path", ["/api/storage/backup-download?name=" + BK, "/api/health/export", "/api/viz/export", "/api/ml/report"])
def test_other_http_methods_serve_no_export_body(live, method, path):
    c, a, r = live
    _seed_backup(a)
    host, port = r.httpd.server_address
    req = f"{method} {path} HTTP/1.1\r\nHost: x\r\nX-Token: {r.token}\r\nContent-Length: 2\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{{}}".encode()
    st, data = raw(host, port, req)
    assert not _leaks(st, data) and st != 200 or method == "OPTIONS" or method == "HEAD", (method, path, st)


def test_range_conditional_and_cors_headers_do_not_unlock_the_download(live):
    c, a, r = live
    _seed_backup(a)
    for h in ({"Range": "bytes=0-10"}, {"If-None-Match": "*"}, {"If-Modified-Since": "Sat, 01 Jan 2000 00:00:00 GMT"}, {"Origin": "http://evil.example"}, {"X-Forwarded-For": "127.0.0.1"}, {"X-HTTP-Method-Override": "POST"}, {"Accept": "text/event-stream"}):
        st, b = c.call("GET", "/api/storage/backup-download?name=" + BK, None, h)
        assert refused(st, b) or (st == 403 and b"unexpected Host or Origin" in b), (h, st, b[:100])


def test_docs_and_job_prefix_routes_do_not_read_outside_the_docs_folder(live):
    c, a, r = live
    for p in ("/api/docs/../../data/raw/SPY.csv", "/api/docs/%2e%2e/%2e%2e/README.md", "/api/docs/..%5c..%5cREADME", "/api/docs//etc/passwd", "/api/docs/%2fetc%2fpasswd", "/api/job/../../etc/passwd", "/api/job/%2e%2e"):
        st, b = c.call("GET", p)
        assert b"root:" not in b and b"Date,Open" not in b and st != 200, (p, st, b[:80])


# ------------------------------------------------------------------------------------------------------------ resolvers
def _viz(c, extra=None, builder="ou_paths"):
    return c.call("POST", "/api/viz/export", {"builder": builder, "params": {}, "format": "csv", **(extra or {})})


def test_client_supplied_claims_cannot_change_the_resolver_answer(live):
    c, a, r = live
    ok = _viz(c)
    assert ok[0] == 200 and not refused(*ok)
    for extra in ({"origin": "synthetic_simulation"}, {"datasets": [DERIVED_YES]}, {"dataset": DERIVED_YES}):
        st, b = _viz(c, extra, builder="no_such")
        assert refused(st, b), extra
        st, b = _viz(c, extra)                                                                  # extra keys are rejected by the handler or ignored: never a reason to widen
        assert st in (200, 400) and not (st == 200 and False)
    for bad in ("OU_PATHS", " ou_paths", "ou_paths ", "ou_paths\u200b", "ou_paths\x00"):
        assert refused(*_viz(c, builder=bad)), repr(bad)
    assert refused(*c.call("POST", "/api/viz/export", {"builder": ["ou_paths"], "params": {}, "format": "csv"}))
    assert refused(*c.call("POST", "/api/viz/export", {"builder": None}))


@pytest.mark.parametrize("answer", [None, [], (), [""], ["unknown/dataset"], ["simulated/fundamentals", "unknown/dataset"], ["simulated/fundamentals", "yahoo/equity_etf_daily"], "simulated/fundamentals-typo"])
def test_unknown_empty_mixed_and_wrong_resolver_answers_are_refused(live, answer):
    c, a, r = live
    gate.register_route_datasets("/api/viz/export", lambda req: answer)
    assert refused(*_viz(c)), answer


def test_a_raising_resolver_is_refused_and_the_handler_does_not_run(live):
    c, a, r = live
    ran = []
    orig = a.extra_post["/api/viz/export"]
    a.extra_post["/api/viz/export"] = lambda b=None: (ran.append(1), orig(b))[1]

    def boom(req):
        raise RuntimeError("resolver failure")

    gate.register_route_datasets("/api/viz/export", boom)
    assert refused(*_viz(c)) and ran == []


def test_a_resolver_registered_for_one_route_does_not_unlock_a_route_that_has_none(live):
    c, a, r = live
    gate.register_route_datasets("/api/viz/export", lambda req: [DERIVED_YES])
    for p in ("/api/health/export", "/api/research/export", "/api/fund/pit/export", "/api/ml/report/build"):
        assert refused(*c.call("POST", p, {"builder": "ou_paths"})), p


# ------------------------------------------------------------------------------------------------------------ runtime default-deny
def test_a_classless_route_with_a_csv_text_or_rows_payload_is_refused_at_run_time(tree):
    for payload in ({"rows": [[1, 2], [3, 4]]}, "a,b\n1,2\n3,4\n", b"bytes", [{"a": 1, "b": 2}]):
        with pytest.raises(registry.LicenceError):
            gate.route_result_guard("/api/zz/late", payload)


@pytest.mark.xfail(strict=True, reason="R7-D1: the runtime default-deny (looks_tabular) recognises bytes, CSV-looking text, lists of rows and dicts with a few data-like keys. A classless route added after start that returns a base64 zip, a "
                   "base64 or hex string, parallel column arrays ({'dates': [...], 'close': [...]}), a dict of columns under another key, or rows nested deeper than 3 is served UNGATED under an activation record (probed: all four pass).")
@pytest.mark.parametrize("payload", [{"zip_base64": base64.b64encode(b"PK\x03\x04" + b"x" * 200).decode()}, {"dates": ["2024-01-01"] * 40, "close": [1.0] * 40}, {"payload": {"a": {"b": {"c": {"rows": [[1, 2], [3, 4]]}}}}},
                                     {"blob": "50" * 300}])
def test_a_classless_route_returning_other_dataset_shapes_is_refused_at_run_time(tree, payload):
    with pytest.raises(registry.LicenceError):
        gate.route_result_guard("/api/zz/late", payload)


def test_a_misclassified_route_is_served_because_the_class_decides_and_the_payload_is_not_inspected(app, tree):  # noqa: F811
    """Observation (limit, not a pin): a route the table calls 'none' that returns rows is served; the class is the implementer's, unverified. Classified routes are never inspected at run time."""
    app.extra_get["/api/zz/plain-rows"] = lambda q=None: {"rows": [[1, 2], [3, 4]]}
    try:
        route_classes.ROUTE_TABLE["/api/zz/plain-rows"] = ("none", "planted")
        r = server.start(app, "127.0.0.1", 0)
        try:
            st, b = Client(r).call("GET", "/api/zz/plain-rows")
        finally:
            r.stop()
    finally:
        route_classes.ROUTE_TABLE.pop("/api/zz/plain-rows", None)
    assert st == 200 and b"rows" in b


def test_the_class_table_changes_the_mapping_digest_for_every_table(monkeypatch):
    base = S.mapping_digest()
    key = next(iter(route_classes.ROUTE_TABLE))
    cls, why = route_classes.ROUTE_TABLE[key]
    monkeypatch.setitem(route_classes.ROUTE_TABLE, key, ("export" if cls != "export" else "none", why))
    d1 = S.mapping_digest()
    monkeypatch.setitem(route_classes.ROUTE_TABLE, key, (cls, why + "."))
    d2 = S.mapping_digest()
    monkeypatch.setitem(route_classes.ROUTE_TABLE, key, (cls, why))
    pk = next(iter(route_classes.PREFIX_TABLE))
    pv = route_classes.PREFIX_TABLE[pk]
    monkeypatch.setitem(route_classes.PREFIX_TABLE, pk, ("none", pv[1]))
    d3 = S.mapping_digest()
    monkeypatch.setitem(route_classes.PREFIX_TABLE, pk, pv)
    monkeypatch.setitem(route_classes.ROUTE_TABLE, "/api/zz/added", ("none", "x"))
    d4 = S.mapping_digest()
    monkeypatch.delitem(route_classes.ROUTE_TABLE, "/api/zz/added")
    assert len({base, d1, d2, d3, d4}) == 5 and S.mapping_digest() == base


# ------------------------------------------------------------------------------------------------------------ class versus payload
def test_the_route_class_claims_for_provider_series_the_internal_futures_route_returns_the_whole_series(app, tree):  # noqa: F811
    """Observation (honest limit, not pinned): an 'internal' route returns the complete downloaded provider close series (dates + close arrays) as JSON to any API client; the gate treats it as internal display and looks_tabular does not
    see parallel arrays. The class reason says nothing leaves the working tree. Reported in the stage-4 report as a limit the owner must accept."""
    import numpy as np
    import pandas as pd
    from src.assets.free_data.store import DownloadStore
    n = 120
    d = pd.bdate_range("2024-01-01", periods=n)
    DownloadStore(app.root).save_frame("futures", "YF_ES", pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "close": 100 + np.arange(n) * 0.1}), {"item": "series", "source": "Yahoo Finance", "as_of": str(d[-1].date()), "first_date": str(d[0].date()), "bars": n})
    r = server.start(app, "127.0.0.1", 0)
    try:
        st, b = Client(r).call("GET", "/api/futures/series?name=YF_ES")
    finally:
        r.stop()
    j = json.loads(b)
    assert st == 200 and len(j["close"]) == n and gate.route_class("/api/futures/series") == "internal" and not gate.looks_tabular(j)


def test_every_export_class_route_in_the_table_is_refused_over_http_without_a_resolver(live):
    c, a, r = live
    _seed_backup(a)
    exp = sorted(p for p, (cls, _w) in route_classes.ROUTE_TABLE.items() if cls == "export")
    assert len(exp) >= 11
    getters = set(a.extra_get)
    for p in exp:
        if p == "/api/viz/export":
            continue
        st, b = c.call("GET" if p in getters else "POST", p + ("?name=" + BK if "download" in p else ""), None if p in getters else {})
        assert refused(st, b) or st in (400, 404, 405), (p, st, b[:100])
        assert not _leaks(st, b), p


# ------------------------------------------------------------------------------------------------------------ concurrency and toctou
def test_concurrent_requests_never_serve_an_export_under_a_record_that_is_then_damaged(app, tree):  # noqa: F811
    r = server.start(app, "127.0.0.1", 0)
    c = Client(r)
    _seed_backup(app)
    served, stop = [], threading.Event()

    def hammer():
        while not stop.is_set():
            st, b = c.call("GET", "/api/storage/backup-download?name=" + BK)
            if _leaks(st, b):
                served.append(st)

    ts = [threading.Thread(target=hammer) for _ in range(8)]
    try:
        [t.start() for t in ts]
        f = tree / "config" / "gate_activation.json"
        good = f.read_text()
        for i in range(12):
            f.write_text("{" if i % 2 else good)
        f.write_text("{")
    finally:
        stop.set(); [t.join(10) for t in ts]; r.stop()
    assert served == []


def test_a_same_size_same_mtime_in_place_corruption_is_noticed_only_after_the_cache_window(app, tree):  # noqa: F811
    """Observation of the cache: the activation cache is keyed by (mtime_ns, size, inode) for ACTIVATION_TTL_SECONDS; a corruption that restores size and mtime is not seen inside that window, but it can only make the gate stricter once seen."""
    import os
    f = tree / "config" / "gate_activation.json"
    assert gate.current_mode()["source"] == "activation_record"
    st = os.stat(f)
    data = f.read_bytes()
    f.write_bytes(data.replace(b"enforce", b"enfXrce"))
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    stale = gate.current_mode()["source"]
    gate._ACTIVATION_CACHE.clear()
    assert stale in ("activation_record", "activation_record_invalid") and gate.current_mode()["source"] == "activation_record_invalid"
    assert gate.ACTIVATION_TTL_SECONDS <= 30
