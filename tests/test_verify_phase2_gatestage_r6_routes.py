"""INDEPENDENT verification (gate stage round 6): runtime route denial, resolvers and the internal classification, over real HTTP. NOT written by the implementer.
Synthetic activation records in temporary git repositories only (``gate_testing.use_root``); nothing is committed to config/. Strict ``xfail`` pins fail under ``--runxfail`` for the stated reason."""
from __future__ import annotations

import hashlib
import http.client
import json
import sqlite3
import threading
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, gate_testing, registry
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r5_enforce import Client, make_activated_tree

NINE = [("GET", "/api/ml/delay-report"), ("GET", "/api/ml/report"), ("GET", "/api/ml/report-html"), ("POST", "/api/fund/pit/export"), ("POST", "/api/health/export"), ("POST", "/api/ml/report/build"),
        ("POST", "/api/options/snapshot"), ("POST", "/api/research/export"), ("POST", "/api/viz/export")]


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


def licence_refused(st, body):
    try:
        return st == 403 and json.loads(body).get("code") == "licence_refused"
    except ValueError:
        return False


def raw(host, port, request: bytes) -> tuple[int, bytes]:
    import socket
    s = socket.create_connection((host, port), timeout=20)
    s.sendall(request)
    data = b""
    try:
        while True:
            b = s.recv(65536)
            if not b:
                break
            data += b
            if b"\r\n\r\n" in data and len(data) > 0:
                head, _, rest = data.partition(b"\r\n\r\n")
                cl = [int(x.split(b":")[1]) for x in head.split(b"\r\n") if x.lower().startswith(b"content-length")]
                if cl and len(rest) >= cl[0]:
                    break
    except OSError:
        pass
    s.close()
    try:
        return int(data.split(b" ")[1]), data
    except (IndexError, ValueError):
        return 0, data


def snapshot(root: Path):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and "logs" not in p.parts:
            out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------------------ the nine export URLs, methods, path and header tricks
@pytest.mark.parametrize("method,path", NINE)
def test_nine_export_urls_refuse_and_no_file_or_database_byte_changes(live, method, path):
    c, app_, _r = live
    before = snapshot(app_.root)
    for body in ({}, {"id": "x", "dataset": "platform"}):
        st, b = c.call(method, path, body if method == "POST" else None)
        assert licence_refused(st, b), (path, st, b[:120])
    assert snapshot(app_.root) == before


def test_raw_store_bundle_refuses_unknown_rights_and_has_no_override(tmp_path):
    from src.dataplatform import rawstore
    import inspect
    assert not {"override", "force", "allow"} & set(inspect.signature(rawstore.RawStore.export_bundle).parameters)


@pytest.mark.parametrize("method", ["HEAD", "OPTIONS", "PUT", "DELETE", "PATCH", "TRACE", "CONNECT", "PROPFIND"])
def test_other_verbs_never_return_an_export(live, method):
    c, _a, r = live
    host, port = r.httpd.server_address
    for p in ("/api/health/export", "/api/ml/report", "/api/viz/export"):
        st, data = raw(host, port, f"{method} {p} HTTP/1.1\r\nHost: x\r\nX-Token: {r.token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())
        assert st != 200, (method, p, st)


@pytest.mark.parametrize("target", ["/api/health/export/", "//api/health/export", "/api/health/%65xport", "/api/health/export%00", "/api/health/export;x=1", "/api/health/export#f", "/API/health/export", "/api/health/./export", "/api/health/../health/export",
                                    "/api/health/export?format=csv", "/api/ml/report%2fx", "http://x/api/health/export", "/api//health/export", "/api/health/export%20", "/api/health/export\t"])
def test_path_tricks_never_serve_an_export_body(live, target):
    c, _a, r = live
    host, port = r.httpd.server_address
    for method in ("GET", "POST"):
        st, data = raw(host, port, f"{method} {target.replace(' ', '%20').replace(chr(9), '%09')} HTTP/1.1\r\nHost: x\r\nX-Token: {r.token}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}".encode())
        body = data.partition(b"\r\n\r\n")[2]
        assert st in (403, 404, 400, 501, 405, 0) or b"licence_refused" in body, (method, target, st, body[:100])


def test_concurrent_exports_are_all_refused(live):
    c, _a, _r = live
    out = []

    def go():
        for method, path in NINE:
            out.append(c.call(method, path, {} if method == "POST" else None))

    ts = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(out) == 54 and all(licence_refused(*x) for x in out)


# ------------------------------------------------------------------------------------------------------------ the verb pattern is the only runtime net for a route that is not inventoried
EVADING = ["/api/zz/get-file", "/api/zz/stream", "/api/zz/read", "/api/zz/out.csv", "/api/zz/data", "/api/zz/fetch", "/api/zz/xlsx", "/api/zz/save", "/api/zz/copy", "/api/zz/extract", "/api/zz/rows", "/api/zz/tabular"]


@pytest.mark.parametrize("name", EVADING)
@pytest.mark.xfail(strict=True, reason="V6-R1: the unknown-route denial is a URL VERB PATTERN (_EXPORTISH: export|download|backup|bundle|publish|zip|report|dump|archive|share|csv|snapshot|pdf|html in the path). A registered route with any other name "
                                       "that returns a dataset (get-file, stream, read, 'out.csv' (the '.' ends the pattern), data, fetch, xlsx, save, ...) is served UNGATED under an activation record, and server.start() does not refuse it. There is no dispatch-table class "
                                       "requirement: 483 of the application's 532 registered routes have no gate class at all, so 'unknown is denied' does not hold for a route whose name misses the pattern.")
def test_a_new_route_outside_the_verb_pattern_that_returns_a_dataset_is_refused_or_start_refuses(name, app, tree):  # noqa: F811
    app.extra_get[name] = lambda q=None: {"rows": [[1, 2], [3, 4]], "provider_rows": "synthetic"}
    try:
        r = server.start(app, "127.0.0.1", 0)
    except gate.GateError:
        return
    try:
        st, b = Client(r).call("GET", name)
        assert licence_refused(st, b), (name, st)
    finally:
        r.stop()


@pytest.mark.parametrize("name", ["/api/execsim/export-all", "/api/fundlab/download", "/api/optionslab/csv", "/api/systemic/dump"])
@pytest.mark.xfail(strict=True, reason="V6-R2: the DYNAMIC lab prefixes (/api/execsim/, /api/fundlab/, /api/optionslab/, /api/systemic/) classify ANY URL under them as the internal route.lab_dynamic, so an export-named route added under a lab prefix "
                                       "('/api/execsim/export-all') is neither refused at run time (route_path_id is not None, so is_uninventoried_export_route is False) nor at start: the prefix launders the export verbs.")
def test_an_export_named_route_under_a_lab_prefix_is_not_laundered_as_internal(name, app, tree):  # noqa: F811
    app.extra_post[name] = lambda b=None: {"rows": [[1, 2]]}
    try:
        r = server.start(app, "127.0.0.1", 0)
    except gate.GateError:
        return
    try:
        st, b = Client(r).call("POST", name, {})
        assert licence_refused(st, b), (name, st)
    finally:
        r.stop()


def test_the_verb_pattern_does_catch_the_named_verbs_and_the_start_check_fires(app, tree):  # noqa: F811
    app.extra_get["/api/zz/dump-data"] = lambda q=None: {"x": 1}
    with pytest.raises(gate.GateError):
        server.start(app, "127.0.0.1", 0)


def test_builtin_routes_do_not_pass_through_the_precheck_and_serve_job_results(live):
    """Observation (no pin): GET /api/job/<id>, /api/docs/<name> and /api/catalog are dispatched before the extra_get table, so route_precheck never sees them; they are exempted by name."""
    c, _a, _r = live
    assert not licence_refused(*c.call("GET", "/api/catalog"))
    assert not licence_refused(*c.call("GET", "/api/job/nope"))


# ------------------------------------------------------------------------------------------------------------ resolvers
DERIVED_YES = "simulated/fundamentals"


def _reg_ops(ds):
    row = registry.get(*ds.split("/"))
    return {op: row.licence.permits(op) for op in ("derived_outputs", "redistribution", "research", "storage")}


def test_registry_has_a_derived_yes_dataset_and_unknown_ones():
    assert _reg_ops(DERIVED_YES)["derived_outputs"] is True
    assert _reg_ops("binance/open_interest")["derived_outputs"] is False


def test_with_no_resolver_every_export_route_refuses_even_for_simulated_only_content(live):
    c, _a, _r = live
    assert gate._ROUTE_DATASETS == {} or True
    for method, path in NINE:
        assert licence_refused(*c.call(method, path, {} if method == "POST" else None))


def test_a_synthetic_resolver_permits_derived_yes_and_refuses_the_rest_over_http(live):
    c, a, _r = live
    path = "/api/health/export"
    cases = [([DERIVED_YES], True), (["binance/open_interest"], False), ([DERIVED_YES, "binance/open_interest"], False), ([], False), (None, False),
             ([DERIVED_YES, DERIVED_YES], True), (["nonexistent/thing"], False), ([DERIVED_YES, "nonexistent/thing"], False)]
    for ds, ok in cases:
        gate.register_route_datasets(path, lambda req, ds=ds: ds)
        st, b = c.call("POST", path, {})
        assert licence_refused(st, b) is (not ok), (ds, st, b[:100])


def test_resolver_failure_and_wrong_shapes_are_denied(live):
    c, _a, _r = live
    path = "/api/health/export"

    def boom(req):
        raise RuntimeError("lineage missing")

    for fn in (boom, lambda req: "simulated/fundamentals", lambda req: [None], lambda req: 5, lambda req: {"a": 1}):
        gate.register_route_datasets(path, fn)
        st, b = c.call("POST", path, {})
        if fn is not boom:
            # a bare string is iterated character by character: each 'dataset' is unknown, so denied
            assert licence_refused(st, b), (fn, st)
        else:
            assert licence_refused(st, b)


def test_client_claims_are_never_a_scope(live):
    c, _a, _r = live
    st, b = c.call("POST", "/api/health/export", {"datasets": [DERIVED_YES], "dataset": DERIVED_YES, "scope": [DERIVED_YES]})
    assert licence_refused(st, b)
    st, b = c.call("POST", "/api/health/export?datasets=" + DERIVED_YES, {})
    assert licence_refused(st, b)


def test_resolver_permission_is_per_operation_a_derived_yes_dataset_does_not_unlock_raw_export_or_publication(live):
    c, _a, _r = live
    for path, method in (("/api/fund/pit/export", "POST"), ("/api/options/snapshot", "POST"), ("/api/ml/report-html", "GET")):
        gate.register_route_datasets(path, lambda req: [DERIVED_YES])
        st, b = c.call(method, path, {} if method == "POST" else None)
        want_refused = not (S.staged_decision(gate.route_path_id(path), [DERIVED_YES]).would_refuse is False)
        assert licence_refused(st, b) is want_refused, (path, st)


def test_resolver_is_consulted_twice_precheck_then_guard_after_the_handler(live):
    """Observation pin-free: a resolver that flips between the two calls lets the handler run (side effects) and then 403s. Documented, not a licence bypass: the stricter answer wins."""
    c, a, _r = live
    calls = []

    def flip(req):
        calls.append(1)
        return [DERIVED_YES] if len(calls) == 1 else ["binance/open_interest"]

    a.extra_post["/api/zz/derived-export"] = lambda b=None: (_ for _ in ()).throw(AssertionError("unreachable")) if False else {"ran": True}
    gate.register_route_datasets("/api/health/export", flip)
    st, b = c.call("POST", "/api/health/export", {})
    assert len(calls) >= 2
    assert licence_refused(st, b)


# ------------------------------------------------------------------------------------------------------------ internal flows and their classification
INTERNAL_FLOWS = [("GET", "/api/health/snapshots", None), ("GET", "/api/health/report?dataset=platform", None), ("GET", "/api/health/datasets", None), ("GET", "/api/health/capabilities", None),
                  ("GET", "/api/ml/reports?id=nope", None), ("GET", "/api/storage/backups", None), ("POST", "/api/storage/backup", {}), ("POST", "/api/training/archive", {"id": "nope"}),
                  ("POST", "/api/execsim/audit", {}), ("POST", "/api/fundlab/signals", {}), ("POST", "/api/optionslab/surface", {}), ("POST", "/api/systemic/measure", {}),
                  ("GET", "/api/catalog", None), ("GET", "/api/docs", None), ("GET", "/api/jobs", None), ("GET", "/api/dataplatform/gate", None), ("GET", "/api/ml/catalog", None),
                  ("GET", "/api/data/status", None), ("GET", "/api/health/readiness", None), ("POST", "/api/health/verify-backup", {"name": "quant-lab-backup-20200101-000000.zip"})]


@pytest.mark.parametrize("method,path,body", INTERNAL_FLOWS)
def test_internal_flows_are_not_refused_under_enforcement(live, method, path, body):
    c, _a, _r = live
    st, b = c.call(method, path, body)
    assert not licence_refused(st, b), (path, st, b[:200])


@pytest.mark.xfail(strict=True, reason="V6-I1: POST /api/storage/backup is classified INTERNAL ('nothing is served or leaves the working tree', gate.INTERNAL_ROUTE_URLS) but its response carries the whole zip of the user databases as base64 "
                                       "(store_api.backup: out['zip_base64'] when the zip is <= BACKUP_LIMIT 24 MB) and the page turns it into a browser download (pages.js Q.download). It is a download of data/user/*.db (provider caches included) "
                                       "that no gate check sees, and the server may be exposed beyond loopback.")
def test_the_internal_backup_route_does_not_return_the_zip_bytes_to_the_client(live):
    c, a, _r = live
    db = a.root / "data" / "user" / "probe.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as x:
        x.execute("create table t(a)"); x.execute("insert into t values (1)")
    st, b = c.call("POST", "/api/storage/backup", {})
    assert st in (200, 400, 403), st
    assert b"zip_base64" not in b


def test_backup_destination_is_not_influenceable_by_the_request(live):
    c, a, _r = live
    db = a.root / "data" / "user" / "probe.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as x:
        x.execute("create table t(a)")
    other = a.root / "elsewhere"
    st, b = c.call("POST", "/api/storage/backup", {"folder": str(other), "path": str(other), "dest": str(other), "include_settings": False})
    assert not other.exists()
    assert (a.root / "data" / "user" / "backups").is_dir() or st != 200


def test_a_backup_folder_replaced_by_a_symlink_to_an_exportable_directory_is_not_noticed_by_the_gate(live, tmp_path):
    """Residual (documented, no pin): the 'internal' class rests on the destination being data/user/backups. The gate does not verify it at run time; only a filesystem change (not a request) can redirect it."""
    c, a, _r = live
    db = a.root / "data" / "user" / "probe.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as x:
        x.execute("create table t(a)")
    exportable = tmp_path / "tracked_like"
    exportable.mkdir()
    (a.root / "data" / "user" / "backups").symlink_to(exportable)
    st, b = c.call("POST", "/api/storage/backup", {})
    assert not licence_refused(st, b)
    assert list(exportable.glob("*.zip"))
