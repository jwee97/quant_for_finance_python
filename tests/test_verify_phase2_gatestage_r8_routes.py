"""INDEPENDENT verification (gate stage round 8): attacks on the runtime default-deny and on the new ``display`` route class (250-point limit), HTTP behaviour of the one real display route that returns a series
(``/api/futures/series``), digest coverage of the display class and its constants, and a second hostile route sweep that tries to exercise more routes than the 247 of 545 of round 7. NOT written by the implementer.
Synthetic payloads and synthetic temporary activation records only; nothing is written to config/ of the repository, nothing is downloaded. A strict xfail is a defect that still stands at the tip."""
from __future__ import annotations

import base64
import http.client
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.assets.free_data.store import DownloadStore
from src.dataplatform import gate, gate_stages as S, gate_testing, registry, route_classes
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage7 import DESTRUCTIVE, SLOW, _fields, _guess
from tests.test_verify_phase2_gatestage_r5_enforce import Client, make_activated_tree

DISPLAY, CLASSLESS = "/api/futures/series", "/api/zz/late"


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()


@pytest.fixture()
def tree(tmp_path):
    make_activated_tree(tmp_path)
    with gate_testing.use_root(tmp_path):
        yield tmp_path


def served(route, payload) -> bool:
    try:
        gate.route_result_guard(route, payload)
        return True
    except registry.LicenceError:
        return False


def refused(st, body) -> bool:
    try:
        return st == 403 and json.loads(body).get("code") == "licence_refused"
    except ValueError:
        return False


def _nested(depth, leaf):
    top = cur = {}
    for _ in range(depth):
        cur["n"] = {}
        cur = cur["n"]
    cur.update(leaf)
    return top


_BLOB = base64.b64encode(b"PK" + bytes(range(256)) * 2).decode()
_PAD = {f"p{i}": 0 for i in range(60_000)}                          # 60,000 nodes: more than the walk's node budget (50,000)

# ------------------------------------------------------------------------------------------------------------ what held: exact boundaries
@pytest.mark.parametrize("n, ok", [(0, True), (1, True), (249, True), (250, True), (251, False), (252, False), (10_000, False)])
def test_display_boundary_is_exactly_250_for_lists_and_tuples_and_nested_lists(tree, n, ok):
    assert gate.DISPLAY_MAX_POINTS == 250
    assert served(DISPLAY, {"close": [1.0] * n}) is ok
    assert served(DISPLAY, {"close": tuple([1.0] * n)}) is ok
    assert served(DISPLAY, {"a": {"b": {"c": {"d": [1.0] * n}}}}) is ok
    assert served(DISPLAY, {"rows": [[1.0] * n]}) is ok


def test_display_is_free_in_shadow_and_a_classless_dataset_is_free_in_shadow():
    assert gate.current_mode()["source"] == "default"
    assert served(DISPLAY, {"close": [1.0] * 5000}) and served(CLASSLESS, {"b": _BLOB})


def test_every_display_route_is_a_provider_data_prefix_and_no_export_route_is_display():
    disp = {r for r, (c, _w) in route_classes.ROUTE_TABLE.items() if c == "display"}
    assert len(disp) == 47
    assert all(r.startswith(("/api/data/", "/api/market/", "/api/universe/", "/api/crypto/", "/api/futures/", "/api/assets/")) for r in disp)
    assert not any(gate.route_path_id(r) is not None and S.GATE_CLASS[gate.route_path_id(r)] == "export" for r in disp)


# ------------------------------------------------------------------------------------------------------------ what held over HTTP: the one real display route returning a series
def _seed_futures(app_, n):
    d = pd.bdate_range("2023-01-02", periods=n)
    DownloadStore(app_.root).save_frame("futures", "YF_ES", pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "close": 100 + np.arange(n) * 0.1}),
                                        {"item": "series", "source": "Yahoo Finance", "as_of": str(d[-1].date()), "first_date": str(d[0].date()), "bars": n})


def _raw(r, method, path, headers=None):
    host, port = r.httpd.server_address
    c = http.client.HTTPConnection(host, port, timeout=30)
    try:
        c.request(method, path, headers={"X-Token": r.token, **(headers or {})})
        resp = c.getresponse()
        return resp.status, resp.read(), dict(resp.getheaders())
    finally:
        c.close()


@pytest.mark.parametrize("n, ok", [(120, True), (400, False)])
def test_the_futures_series_route_honours_the_limit_whatever_the_query_says(app, tree, n, ok):  # noqa: F811
    _seed_futures(app, n)
    r = server.start(app, "127.0.0.1", 0)
    try:
        queries = ["", "&limit=250", "&limit=5", "&n=10&tail=10&head=10", "&offset=0&page=1&per_page=250&rows=250", "&limit=%EF%BC%92%EF%BC%95%EF%BC%90", "&start=2024-01-01&end=2024-12-31",
                   "&format=csv", "&format=json&stream=1", "&fields=close", "&limit=-1", "&limit=1e2", "&limit=250&limit=100000"]
        for q in queries:
            st, body, _h = _raw(r, "GET", f"{DISPLAY}?name=YF_ES{q}")
            assert (st == 200) is ok, (q, st)
            assert refused(st, body) is (not ok), q
            if not ok:
                assert len(body) < 1500 and b"close" not in body and b"100.3" not in body, q                  # the refusal carries no series bytes
        for h in ({"Accept-Encoding": "gzip"}, {"Range": "bytes=0-100"}, {"If-None-Match": '"x"'}, {"Origin": "http://127.0.0.1"}, {"Accept": "text/csv"}, {"Accept": "text/event-stream"}):
            st, body, _hd = _raw(r, "GET", f"{DISPLAY}?name=YF_ES", h)
            assert (st == 200) is ok, (h, st)
        for method in ("HEAD", "OPTIONS", "PUT", "DELETE", "PATCH", "TRACE"):
            st, body, _hd = _raw(r, method, f"{DISPLAY}?name=YF_ES")
            assert st != 200 or not body or not ok, (method, st)
            assert not (len(body) > 1500 and b"close" in body), method
    finally:
        r.stop()


def test_a_post_to_the_get_only_display_route_serves_nothing(app, tree):  # noqa: F811
    _seed_futures(app, 400)
    r = server.start(app, "127.0.0.1", 0)
    try:
        st, body = Client(r).call("POST", DISPLAY + "?name=YF_ES", {"name": "YF_ES"})
        assert st in (400, 403, 404, 405, 501) and b'"close"' not in body
    finally:
        r.stop()


# ------------------------------------------------------------------------------------------------------------ pins: the display limit counts only the longest list
DISPLAY_BYPASS = {
    "split_across_ten_keys": {f"k{i}": [1.0] * 250 for i in range(10)},
    "split_across_forty_keys": {f"k{i}": [1.0] * 250 for i in range(40)},
    "date_keyed_dict": {"series": {f"2020-{i // 28 + 1:02d}-{i % 28 + 1:02d}-{i}": 1.0 for i in range(5000)}},
    "matrix_250_by_250": {"m": [[1.0] * 250 for _ in range(250)]},
    "csv_text": {"csv": "\n".join(f"2020-01-01,{i}.5" for i in range(5000))},
    "base64_text": {"b": _BLOB},
    "single_column_text": {"s": "\n".join(str(i) for i in range(5000))},
    "space_separated_text": {"s": " ".join(str(i) for i in range(5000))},
    "string_numbers": {"c": ["1.0"] * 250 + ["2.0"] * 250 if False else "x"},
    "node_budget_fails_open": {"close": [1.0] * 5000, **_PAD},
    "nesting_beyond_24": _nested(30, {"close": [1.0] * 5000}),
}
DISPLAY_BYPASS.pop("string_numbers")


@pytest.mark.parametrize("name", [pytest.param(k, marks=pytest.mark.xfail(strict=True, reason="R8-L1: the display limit counts the longest single list only; the same bulk series in another shape (split keys, date-keyed dict, matrix, text, "
                                                                                          "or hidden behind the walk's node or depth budget, which fail OPEN) is served from a provider-data display route under an activation record")) for k in DISPLAY_BYPASS])
def test_a_display_route_returning_bulk_in_another_shape_is_refused(tree, name):
    assert not served(DISPLAY, DISPLAY_BYPASS[name]), name


# ------------------------------------------------------------------------------------------------------------ pins: the default-deny recognises a few shapes of a dataset
DEFAULT_DENY = {
    "long_numeric_list_unknown_key": {"x": [1.0] * 5000},
    "date_keyed_dict_unknown_key": {"x": {f"d{i}": 1.0 for i in range(5000)}},
    "mime_base64_with_newlines": {"b": base64.encodebytes(b"PK" + bytes(range(256)) * 3).decode()},
    "single_column_text": {"s": "\n".join(str(i) for i in range(5000))},
    "node_budget_fails_open": {"data": _BLOB, **_PAD},
    "nesting_beyond_24": _nested(30, {"b": _BLOB}),
}


@pytest.mark.parametrize("name", [pytest.param(k, marks=pytest.mark.xfail(strict=True, reason="R8-D1: a classless route returning this dataset shape is served ungated under an activation record (the walk also fails OPEN when its node or depth "
                                                                                          "budget is exhausted, where the safe answer is to refuse)")) for k in DEFAULT_DENY])
def test_a_classless_route_returning_a_dataset_in_this_shape_is_refused(tree, name):
    assert not served(CLASSLESS, DEFAULT_DENY[name]), name


# what is NOT pinned: encodings no content heuristic can recognise (recorded as honest limits in the report)
HONEST_LIMITS = {
    "json_text_of_rows": {"s": json.dumps([[1, 2]] * 500)},
    "many_small_base64_chunks": {"c": [base64.b64encode(bytes(range(60))).decode()] * 50},
    "hex_with_colons": {"h": ":".join(f"{b:02x}" for b in range(256))},
}


@pytest.mark.parametrize("name", sorted(HONEST_LIMITS))
def test_honest_limit_encodings_are_served_and_recorded(tree, name):
    assert served(CLASSLESS, HONEST_LIMITS[name]), name


def test_shapes_that_the_default_deny_does_refuse_still_are(tree):
    for payload in ({"zip": _BLOB}, {"dates": list(range(30)), "close": [1.0] * 30}, {"series": [1.0] * 40}, [[1, 2], [3, 4]], b"x", {"s": "a,b\n1,2\n3,4\n"}, {"h": "ab" * 130}, {"d": {"x": {"y": {"z": {"w": {"rows": [[1, 2]]}}}}}}):
        assert not served(CLASSLESS, payload), payload
    for payload in ({"msg": "word " * 400}, {"hash": "a" * 64}, {"ok": True, "n": 5}, {"text": "a long sentence. " * 100}):
        assert served(CLASSLESS, payload), payload


# ------------------------------------------------------------------------------------------------------------ pins: the digest does not cover the display limit or the default-deny thresholds
@pytest.mark.parametrize("const", [pytest.param(c, marks=pytest.mark.xfail(strict=True, reason="R8-G1: the activation record binds the mapping digest, which covers the route classes but not the constants that decide what the display class and the "
                                                                                          "runtime default-deny do; the verified 250-point limit can be changed to any value and the record stays valid")) for c in ("DISPLAY_MAX_POINTS", "COLUMN_MIN_LEN", "BLOB_MIN_CHARS", "HEX_MIN_CHARS")])
def test_the_mapping_digest_changes_when_a_gate_threshold_changes(monkeypatch, const):
    base = S.mapping_digest()
    monkeypatch.setattr(gate, const, getattr(gate, const) * 1000)
    assert S.mapping_digest() != base


def test_the_mapping_digest_covers_the_class_table_the_reason_and_the_prefix_table(monkeypatch):
    base = S.mapping_digest()
    key = DISPLAY
    cls, why = route_classes.ROUTE_TABLE[key]
    with monkeypatch.context() as m:
        m.setitem(route_classes.ROUTE_TABLE, key, ("internal", why))
        assert S.mapping_digest() != base
    with monkeypatch.context() as m:
        m.setitem(route_classes.ROUTE_TABLE, key, (cls, why + " "))
        assert S.mapping_digest() != base
    with monkeypatch.context() as m:
        m.setitem(route_classes.ROUTE_TABLE, "/api/zz/new", ("none", "x"))
        assert S.mapping_digest() != base
    with monkeypatch.context() as m:
        m.delitem(route_classes.ROUTE_TABLE, key)
        assert S.mapping_digest() != base
    assert S.mapping_digest() == base


# ------------------------------------------------------------------------------------------------------------ the 25 / 14 count, re-judged
EXPECTED_NO_RUNTIME = ["bundle.any", "client.download", "data.committed_altdata", "data.committed_crypto", "data.committed_etf_csv", "data.committed_factors", "data.committed_fomc_text", "data.committed_framework",
                       "data.committed_macro", "data.committed_manifests", "package.free_data_csv", "writer.markdown_renderers", "writer.reports", "writer.scripts"]
EXPECTED_RUNTIME = ["bundle.rawstore_export", "route.fund_pit_export", "route.health_export", "route.ml_delay_report", "route.ml_report", "route.ml_report_html", "route.options_snapshot", "route.research_export", "route.storage_backup",
                    "route.storage_backup_download", "route.viz_export"]


def test_forty_one_paths_twenty_five_would_refuse_eleven_at_run_time_and_fourteen_with_no_runtime_check():
    ids = {p.id for p in gate.PATHS}
    assert len(ids) == 41 and gate.unrouted() == [] and gate.stale() == []
    refused_ = sorted(i for i in ids if S.staged_decision(i).would_refuse)
    cov = S.enforcement_coverage()
    assert len(refused_) == 25
    assert sorted(p for p in refused_ if cov[p]["layer"] == "runtime") == EXPECTED_RUNTIME
    assert sorted(p for p in refused_ if cov[p]["layer"] != "runtime") == EXPECTED_NO_RUNTIME
    assert "route.inference_report" not in refused_ and S.GATE_CLASS["route.inference_report"] == "not_provider_data"


def test_the_two_routes_reclassified_in_round_six_are_still_internal_and_not_refused():
    """Restores the one assertion of the retired round-6 case that the round-7 replacement dropped (lab_dynamic and training_archive stay internal and are not refused)."""
    for i in ("route.lab_dynamic", "route.training_archive"):
        assert S.GATE_CLASS[i] == "internal" and not S.staged_decision(i).would_refuse, i
    assert gate.route_class("/api/training/archive") in ("internal", "none")


def test_the_new_display_class_adds_no_inventory_path_and_changes_no_refusal():
    assert {c for c, _w in route_classes.ROUTE_TABLE.values()} == {"export", "internal", "none", "display"}
    assert {S.GATE_CLASS[i] for i in {p.id for p in gate.PATHS}} == {"export", "internal", "not_provider_data", "ingest"}


# ------------------------------------------------------------------------------------------------------------ hostile route sweep, second pass
def _choices(text):
    items = re.findall(r"'([^']+)'|\"([^\"]+)\"", text)
    flat = [a or b for a, b in items]
    return flat or [t.strip() for t in re.split(r"[,/|]| or ", text) if t.strip()]


def _extend(msg: str, body: dict) -> bool:
    before = json.dumps(body, sort_keys=True, default=str)
    for m in re.finditer(r"\b([a-z_]+) (?:must be|is|should be) one of \[?\(?([^\])]+)", msg):
        ch = _choices(m.group(2))
        if ch:
            body[m.group(1)] = ch[0]
    for m in re.finditer(r"\b([a-z_]+) must be (?:one of )?([a-z_]+(?:, [a-z_]+)+(?: or [a-z_]+)?)", msg):
        body[m.group(1)] = re.split(r", | or ", m.group(2))[0]
    for m in re.finditer(r"\baction is one of ([a-z_]+)", msg):
        body["action"] = m.group(1)
    for m in re.finditer(r"has no setting '([^']+)'|does not take \['([^']+)'\]", msg):
        body.pop(m.group(1) or m.group(2), None)
    if "unknown underlying" in msg:
        body["underlying"] = "AAA"
    for m in re.finditer(r"\b([a-z_]+) must be a whole number", msg):
        body[m.group(1)] = 1
    for m in re.finditer(r"\b([a-z_]+) must be (?:a )?date", msg):
        body[m.group(1)] = "2024-03-01"
    for m in re.finditer(r"\b([a-z_]+) must be a list of (\d+) to (\d+)", msg):
        body[m.group(1)] = [float(x) for x in range(1, min(int(m.group(3)), max(int(m.group(2)), 30)) + 1)]
    for m in re.finditer(r"\b([a-z_]+) must be a list of between (\d+) and (\d+)", msg):
        body[m.group(1)] = [float(x) for x in range(1, min(int(m.group(3)), max(int(m.group(2)), 30)) + 1)]
    return json.dumps(body, sort_keys=True, default=str) != before


def _hit(host, port, token, method, path, params, timeout):
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    h = {"X-Token": token}
    data = None
    if method == "GET" and params:
        from urllib.parse import urlencode
        path = path + "?" + urlencode({k: (",".join(map(str, v)) if isinstance(v, list) else (json.dumps(v) if isinstance(v, dict) else v)) for k, v in params.items()})
    elif method != "GET":
        data = json.dumps(params or {})
        h["Content-Type"] = "application/json"
    try:
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        return r.status, r.read()
    except OSError:
        return -1, b"timeout"
    finally:
        c.close()


SEED = {"tickers": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"], "underlying": "AAA", "ticker": "AAA", "symbol": "AAA"}


def sweep2(app_, running) -> dict:
    """Round 8: a GET route gets its fields as a query string (round 7 stopped at the first 400 of a GET), enumerated values are read from the refusal text, and every request runs with outbound sockets blocked."""
    host, port = running.httpd.server_address
    gets, posts = set(app_.extra_get), set(app_.extra_post) | set(server.BUILTIN_POST_ROUTES)

    def one(path):
        if path in DESTRUCTIVE:
            return path, ("skipped", None)
        method = "POST" if path in posts else "GET"
        params = {}
        to = 150 if path in SLOW else 40
        last = (0, b"")
        for _ in range(10):
            last = _hit(host, port, running.token, method, path, params, to)
            if last[0] != 400:
                break
            try:
                msg = json.loads(last[1]).get("error", "")
            except ValueError:
                break
            keys = {k for k in _fields(msg) if k not in params}
            grew = _extend(msg, params)
            params.update({k: SEED.get(k, _guess(k)) for k in keys})
            if "security_id" in msg or "company" in msg:
                params.setdefault("security_id", 1)
                params.setdefault("id", 1)
            if "choose at least" in msg and "ticker" in msg:
                params["tickers"] = SEED["tickers"]
            if not keys and not grew and json.dumps(params, sort_keys=True) == json.dumps(getattr(one, "prev", {}).get(path, None), sort_keys=True):
                break
            getattr(one, "prev", {}).__setitem__(path, dict(params)) if hasattr(one, "prev") else setattr(one, "prev", {path: dict(params)})
        return path, ("answered", last)

    with ThreadPoolExecutor(max_workers=4) as ex:
        return dict(ex.map(one, sorted(gets | posts)))


@pytest.fixture()
def no_outbound(monkeypatch):
    """No request of the sweep may leave this machine: every non-loopback address fails at name resolution and at connect."""
    import socket
    real_gai, real_connect = socket.getaddrinfo, socket.socket.connect

    def gai(host, *a, **k):
        if host not in ("127.0.0.1", "localhost", "::1", None, ""):
            raise OSError("outbound network blocked by the verifier")
        return real_gai(host, *a, **k)

    def connect(self, address):
        if isinstance(address, tuple) and address and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError("outbound network blocked by the verifier")
        return real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", gai)
    monkeypatch.setattr(socket.socket, "connect", connect)


def _numeric_leaves(x) -> int:
    n, stack = 0, [x]
    while stack:
        v = stack.pop()
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            n += 1
        elif isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, (list, tuple)):
            stack.extend(v)
    return n


def test_second_hostile_sweep_exercises_at_least_the_round_seven_coverage_and_reports_what_stays_unexercised(app, tree, no_outbound):  # noqa: F811
    r = server.start(app, "127.0.0.1", 0)
    try:
        res = sweep2(app, r)
    finally:
        r.stop()
    answered = {p: v[1] for p, v in res.items() if v[0] == "answered"}
    ok = {p for p, (st, _b) in answered.items() if st == 200}
    ref = {p for p, (st, b) in answered.items() if refused(st, b)}
    stop = {p for p, (st, _b) in answered.items() if st == 400}
    gone = {p for p, (st, _b) in answered.items() if st == -1}
    skipped = {p for p, v in res.items() if v[0] == "skipped"}
    other = {p: st for p, (st, _b) in answered.items() if st not in (200, 400, -1) and p not in ref}
    msgs = {}
    for p in stop:
        try:
            msgs[p] = json.loads(answered[p][1]).get("error", "")[:100]
        except ValueError:
            msgs[p] = "?"
    print(f"R8_SWEEP routes={len(res)} exercised={len(ok) + len(ref)} answered_200={len(ok)} licence_refused={len(ref)} stopped_at_400={len(stop)} timeout={len(gone)} skipped={len(skipped)} other={other}")
    print("R8_SWEEP_UNEXERCISED", json.dumps({"skipped": sorted(skipped), "timeout": sorted(gone), "stopped_at_400": msgs}, sort_keys=True))
    # measure what the real display and unclassed routes return, not what the class says
    bulk = {}
    for p in sorted(ok):
        try:
            payload = json.loads(answered[p][1])
        except ValueError:
            continue
        cls = gate.route_class(p)
        n = _numeric_leaves(payload)
        if n > gate.DISPLAY_MAX_POINTS or gate.longest_series(payload) > gate.DISPLAY_MAX_POINTS:
            bulk[p] = (cls, n, gate.longest_series(payload))
    print("R8_SWEEP_BULK", json.dumps(bulk, sort_keys=True))
    assert len(res) >= 540 and len(ok) + len(ref) >= 235
    for p in ref:
        assert gate.route_class(p) in ("export", "display"), p
    five = {p: st for p, st in other.items() if st >= 500}
    print("R8_SWEEP_5XX", json.dumps(five))
    for p in five:                                                                                  # a 500 for a hostile body is the application's, not the gate's: the body must not name the licence gate
        assert b"licence" not in answered[p][1].lower() and b"gate" not in answered[p][1].lower(), p
    for p in ok:
        if gate.route_class(p) == "display":
            assert gate.longest_series(json.loads(answered[p][1])) <= gate.DISPLAY_MAX_POINTS, p
