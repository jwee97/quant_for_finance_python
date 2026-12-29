"""Gate stage round 6 (implementer's tests; the independent pins are in tests/test_verify_phase2_gatestage_r6_*.py): the central route-class table and start-up refusal, the runtime default-deny of a classless dataset-like
route, the backup route that no longer returns bytes and the licence-gated download that does, the record tracked in git but deleted, duplicate keys, the widened digest, the server-side visualisation resolver and resolve-once,
the scan idioms and the acquisition base links. Synthetic activation records in temporary git repositories only; nothing is written to config/."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_scripts, gate_stages as S, gate_testing, registry, route_classes
from src.webapp import dataplatform_api, server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r5_enforce import Client, make_activated_tree

ROOT = Path(__file__).resolve().parents[1]
DERIVED_YES = "simulated/fundamentals"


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


@pytest.fixture()
def shadow_live(app):  # noqa: F811
    assert gate.current_mode()["source"] == "default"                      # the real repository has no activation record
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


def _routes(a):
    return [*a.extra_get, *a.extra_post, *server.BUILTIN_POST_ROUTES]


# ------------------------------------------------------------------------------------------------------------ V6-R1: every registered route has a declared class
def test_every_registered_route_has_a_declared_class(app):  # noqa: F811
    assert gate.unclassified_routes(_routes(app)) == []
    assert gate.startup_offenders(_routes(app)) == []
    assert len(set(_routes(app))) >= 530


def test_the_table_has_no_stale_entries_and_every_reason_is_one_line(app):  # noqa: F811
    known = set(_routes(app)) | {"/api/catalog", "/api/docs"}
    assert set(route_classes.ROUTE_TABLE) <= known, sorted(set(route_classes.ROUTE_TABLE) - known)
    for r, (cls, why) in {**route_classes.ROUTE_TABLE, **route_classes.PREFIX_TABLE}.items():
        assert cls in ("export", "internal", "none"), r
        assert why and "\n" not in why and len(why) < 400, r


def test_export_class_means_an_inventoried_export_path_and_the_reverse(app):  # noqa: F811
    for r, (cls, _why) in route_classes.ROUTE_TABLE.items():
        pid = gate.route_path_id(r)
        if cls == "export":
            assert pid is not None and S.GATE_CLASS[pid] == "export", r
        if pid is not None and S.GATE_CLASS[pid] == "export" and r not in gate.INTERNAL_ROUTE_URLS:
            assert cls == "export", r


def test_builtin_routes_dispatched_before_the_table_are_classified():
    for r in ("/api/catalog", "/api/docs", "/api/docs/anything", "/api/job/abc"):
        assert gate.route_class(r) in ("internal", "none"), r
    assert gate.route_class("/api/zz/unknown") is None


def test_the_lab_prefixes_no_longer_launder_a_route():
    assert gate.DYNAMIC_ROUTE_PREFIXES == {}
    for r in ("/api/execsim/export-all", "/api/fundlab/download", "/api/optionslab/csv", "/api/systemic/dump"):
        assert gate.route_path_id(r) is None and gate.is_uninventoried_export_route(r) and gate.route_class(r) is None
    assert gate.route_class("/api/execsim/audit") == "internal"


def test_mechanism_a_classless_route_stops_the_server_under_enforcement_and_never_in_shadow(app, tree):  # noqa: F811
    app.extra_get["/api/zz/plain"] = lambda q=None: {"ok": 1}                                  # not export-like, not tabular: only the missing class matters
    with pytest.raises(gate.GateError) as e:
        server.start(app, "127.0.0.1", 0)
    assert "/api/zz/plain" in str(e.value)


def test_a_classless_route_is_served_in_shadow(app):  # noqa: F811
    app.extra_get["/api/zz/plain"] = lambda q=None: {"ok": 1}
    r = server.start(app, "127.0.0.1", 0)
    try:
        st, b = Client(r).call("GET", "/api/zz/plain")
        assert st == 200
    finally:
        r.stop()


@pytest.mark.parametrize("name", ["get-file", "stream", "read", "out.csv", "data", "fetch", "xlsx", "save", "copy", "extract", "rows", "tabular"])
def test_the_twelve_unlisted_names_are_refused_at_start_and_at_run_time(name, app, tree):  # noqa: F811
    route = f"/api/zz/{name}"
    app.extra_get[route] = lambda q=None: {"rows": [[1, 2], [3, 4]]}
    with pytest.raises(gate.GateError):
        server.start(app, "127.0.0.1", 0)
    with pytest.raises(registry.LicenceError):                                                  # a route added after start: the runtime default-deny
        gate.route_result_guard(route, {"rows": [[1, 2], [3, 4]]})


def test_runtime_default_deny_only_touches_classless_tabular_results_under_enforcement(tree):
    gate.route_result_guard("/api/zz/new", {"ok": 1, "n": 5})                                   # not tabular
    gate.route_result_guard("/api/health/snapshots", {"rows": [[1, 2], [3, 4]]})                # classified: its class decides
    for payload in ({"data": [{"a": 1, "b": 2}]}, b"abc", "a,b\n1,2\n3,4\n", [{"a": 1, "b": 2}], {"x": {"records": [[1, 2]]}}):
        with pytest.raises(registry.LicenceError):
            gate.route_result_guard("/api/zz/new", payload)


def test_looks_tabular_cases():
    assert not gate.looks_tabular({"ok": True}) and not gate.looks_tabular("plain text") and not gate.looks_tabular([1, 2, 3]) and not gate.looks_tabular(None)
    assert gate.looks_tabular(b"x") and gate.looks_tabular("a,b\n1,2\n3,4") and gate.looks_tabular([[1, 2], [3, 4]]) and gate.looks_tabular({"rows": [{"a": 1, "b": 2}]})


def test_shadow_never_applies_the_runtime_default_deny():
    gate.route_result_guard("/api/zz/new", {"rows": [[1, 2], [3, 4]]})


# ------------------------------------------------------------------------------------------------------------ V6-I1: backup returns no bytes; the download is an export route
def _db(a):
    db = a.root / "data" / "user" / "probe.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as x:
        x.execute("create table if not exists t(a)"); x.execute("insert into t values (1)")
    return db


def test_backup_writes_a_local_file_and_returns_path_size_and_hash_only(shadow_live):
    c, a, _r = shadow_live
    _db(a)
    st, b = c.call("POST", "/api/storage/backup", {})
    assert st == 200 and b"zip_base64" not in b
    out = json.loads(b)
    z = Path(out["path"])
    assert z.is_file() and out["bytes"] == z.stat().st_size and out["sha256"] == hashlib.sha256(z.read_bytes()).hexdigest()
    assert out["downloadable"] is True


def test_the_download_route_serves_one_named_backup_in_shadow_and_validates_the_name(shadow_live):
    c, a, _r = shadow_live
    _db(a)
    name = json.loads(c.call("POST", "/api/storage/backup", {})[1])["name"]
    st, b = c.call("GET", "/api/storage/backup-download?name=" + name)
    assert st == 200 and json.loads(b)["zip_base64"]
    for bad in ("../x.zip", "x", "quant-lab-backup-1/../../etc.zip", "quant-lab-backup-nope.zip", "", "quant-lab-backup-1.zip%00"):
        st, b = c.call("GET", "/api/storage/backup-download?name=" + bad)
        assert st == 400, (bad, st)


def test_a_backup_symlink_is_not_served(shadow_live, tmp_path):
    c, a, _r = shadow_live
    _db(a)
    name = json.loads(c.call("POST", "/api/storage/backup", {})[1])["name"]
    target = tmp_path / "secret.zip"
    target.write_bytes(b"x")
    link = a.root / "data" / "user" / "backups" / "quant-lab-backup-link.zip"
    link.symlink_to(target)
    assert c.call("GET", "/api/storage/backup-download?name=quant-lab-backup-link.zip")[0] == 400
    assert name


def test_under_enforcement_both_backup_routes_are_export_class_and_refused_without_a_resolver(live):
    c, a, _r = live
    _db(a)
    assert gate.route_class("/api/storage/backup") == "export" and gate.route_class("/api/storage/backup-download") == "export"
    assert refused(*c.call("POST", "/api/storage/backup", {}))
    assert refused(*c.call("GET", "/api/storage/backup-download?name=quant-lab-backup-1.zip"))
    assert not (a.root / "data" / "user" / "backups").exists() or not list((a.root / "data" / "user" / "backups").glob("*.zip"))


def test_the_page_downloads_through_the_download_route_not_the_backup_response():
    js = (ROOT / "src" / "webapp" / "static" / "pages.js").read_text(encoding="utf-8")
    assert "/api/storage/backup-download" in js
    assert "r.zip_base64" not in js and "z.zip_base64" in js


# ------------------------------------------------------------------------------------------------------------ resolve-once and the real resolver
def test_the_resolver_is_asked_once_per_request_and_its_answer_decides_both_checks(live):
    c, a, _r = live
    calls = []

    def flip(req):
        calls.append(1)
        return [DERIVED_YES] if len(calls) == 1 else ["binance/open_interest"]

    gate.register_route_datasets("/api/health/export", flip)
    st, b = c.call("POST", "/api/health/export", {})
    assert len(calls) == 1 and not refused(st, b)                                              # the first answer was derived-yes: the guard does not ask again and cannot flip to a refusal after the handler ran


def test_a_refusal_at_the_precheck_means_the_handler_never_ran(live):
    c, a, _r = live
    ran = []
    original = a.extra_post["/api/health/export"]
    a.extra_post["/api/health/export"] = lambda b=None: (ran.append(1), original(b))[1]
    server_routes = a.extra_post
    calls = []

    def first_no(req):
        calls.append(1)
        return ["binance/open_interest"] if len(calls) == 1 else [DERIVED_YES]

    gate.register_route_datasets("/api/health/export", first_no)
    st, b = c.call("POST", "/api/health/export", {})
    assert refused(st, b) and ran == [] and len(calls) == 1 and server_routes


def test_the_visualisation_resolver_decides_from_the_registry_origin_never_from_the_client():
    assert dataplatform_api.viz_export_datasets({"builder": "ou_paths"}) == (DERIVED_YES,)
    for req in ({}, None, {"builder": "nope"}, {"builder": 5}, {"builder": ["ou_paths"]}, "ou_paths", {"origin": "synthetic_simulation"}, {"builder": "ou_paths", "datasets": ["yahoo/equity_etf_daily"]} and {"builder": "nope"}):
        assert dataplatform_api.viz_export_datasets(req) is None


def test_a_dataset_driven_builder_is_denied(monkeypatch):
    from src.webapp.viz import registry as vr
    entry = dict(vr.REGISTRY["ou_paths"], origin="historical_descriptive")
    monkeypatch.setitem(vr.REGISTRY, "ou_paths", entry)
    assert dataplatform_api.viz_export_datasets({"builder": "ou_paths"}) is None


def test_a_derived_yes_synthetic_figure_export_is_allowed_unknown_and_mixed_are_refused_over_http(live, monkeypatch):
    c, a, _r = live
    ok = c.call("POST", "/api/viz/export", {"builder": "ou_paths", "params": {}, "format": "csv"})
    assert ok[0] == 200 and not refused(*ok), ok[1][:200]
    assert refused(*c.call("POST", "/api/viz/export", {"builder": "no_such", "params": {}, "format": "csv"}))
    assert refused(*c.call("POST", "/api/viz/export", {}))
    gate.register_route_datasets("/api/viz/export", lambda req: [DERIVED_YES, "binance/open_interest"])      # a mixed scope
    assert refused(*c.call("POST", "/api/viz/export", {"builder": "ou_paths", "params": {}, "format": "csv"}))
    from src.webapp.viz import registry as vr
    gate.register_route_datasets("/api/viz/export", dataplatform_api.viz_export_datasets)
    monkeypatch.setitem(vr.REGISTRY, "ou_paths", dict(vr.REGISTRY["ou_paths"], origin="historical_descriptive"))
    assert refused(*c.call("POST", "/api/viz/export", {"builder": "ou_paths", "params": {}, "format": "csv"}))


def test_the_resolver_does_not_unlock_another_export_route(live):
    c, a, _r = live
    for method, path in (("POST", "/api/health/export"), ("POST", "/api/research/export"), ("POST", "/api/options/snapshot"), ("POST", "/api/fund/pit/export")):
        assert refused(*c.call(method, path, {"builder": "ou_paths"})), path


# ------------------------------------------------------------------------------------------------------------ V6-W1 / V6-V1 / V6-M1
def _git(t, *a):
    return subprocess.run(["git", "-c", "user.email=a@b.c", "-c", "user.name=v", *a], cwd=t, capture_output=True, text=True, check=True).stdout.strip()


def test_a_record_tracked_in_the_index_only_and_deleted_still_fails_closed(tmp_path):
    make_activated_tree(tmp_path)
    _git(tmp_path, "add", "config/gate_activation.json")
    (tmp_path / "config" / "gate_activation.json").unlink()
    with gate_testing.use_root(tmp_path):
        m = gate.current_mode()
        assert m["mode"] == "enforce" and m["source"] == "activation_record_invalid"


def test_a_record_deleted_in_a_commit_returns_to_shadow(tmp_path):
    make_activated_tree(tmp_path)
    _git(tmp_path, "add", "-A"); _git(tmp_path, "commit", "-qm", "activate")
    _git(tmp_path, "rm", "-q", "config/gate_activation.json"); _git(tmp_path, "commit", "-qm", "deactivate")
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "default"


def test_a_never_tracked_record_that_is_absent_is_shadow_and_a_layout_without_git_is_shadow(tmp_path):
    make_activated_tree(tmp_path)
    (tmp_path / "config" / "gate_activation.json").unlink()
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "default"
    import shutil
    shutil.rmtree(tmp_path / ".git")
    gate._ACTIVATION_CACHE.clear()
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "default"                                       # documented: without .git there is nothing to say the record was tracked


def test_the_absent_record_question_is_cached_not_asked_per_request(tmp_path, monkeypatch):
    make_activated_tree(tmp_path)
    (tmp_path / "config" / "gate_activation.json").unlink()
    calls = []
    real = S._git
    monkeypatch.setattr(S, "_git", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    with gate_testing.use_root(tmp_path):
        for _ in range(20):
            gate.current_mode()
    assert len(calls) <= 2


def test_duplicate_keys_anywhere_in_the_record_invalidate_it(tmp_path):
    make_activated_tree(tmp_path)
    f = tmp_path / "config" / "gate_activation.json"
    good = f.read_text()
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "activation_record"
        for text in (good.replace('{"activated_on"', '{"mode": "enforce", "activated_on"', 1), good[:-1] + ', "commit": "abc"}'):
            f.write_text(text)
            gate._ACTIVATION_CACHE.clear()
            assert gate.current_mode()["source"] == "activation_record_invalid", text[:80]


def test_the_digest_covers_every_route_surface(tmp_path, monkeypatch):
    base = S.mapping_digest()
    monkeypatch.setitem(gate.INTERNAL_ROUTE_URLS, "/api/health/export", "x")
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setitem(gate.DYNAMIC_ROUTE_PREFIXES, "/api/zz/", "route.lab_dynamic")
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setitem(route_classes.ROUTE_TABLE, "/api/catalog", ("export", "x"))
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setitem(route_classes.PREFIX_TABLE, "/api/job/", ("none", "x"))
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setattr(gate, "_EXPORTISH", __import__("re").compile("nothing"))
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setattr(gate, "_EXPORTISH_EXEMPT", ("/api/",))
    assert S.mapping_digest() != base
    monkeypatch.undo()
    assert S.mapping_digest() == base


# ------------------------------------------------------------------------------------------------------------ V6-S1 scan, V6-Q1 acquisition, V6-D1 record
IDIOMS = {
    "tar_extractall_mode": "import tarfile\ntarfile.open(p, 'r:gz').extractall(d)\n",
    "tar_extractall_member": "import tarfile\nwith tarfile.open(p) as t:\n    t.extractall(d)\n",
    "imsave_from_import": "from matplotlib.pyplot import imsave\nimsave(p, a)\n",
    "mpl_image_imsave": "import matplotlib.image as mi\nmi.imsave(p, a)\n",
    "pyperclip_alias": "import pyperclip as pc\npc.copy(t)\n",
    "nbformat_from_import": "from nbformat import write\nwrite(nb, p)\n",
    "zarr_save_array": "import zarr\nzarr.save_array(p, a)\n",
    "os_open_octal": "import os\nos.open(p, 0o101)\n",
    "os_open_or": "import os\nos.open(p, 1 | 64)\n",
    "os_open_variable": "import os\nos.open(p, flags)\n",
    "os_open_trunc": "import os\nos.open(p, 512)\n",
}
NOT_FLAGGED = {"os_open_readonly": "import os\nos.open(p, 0)\n", "os_open_rdonly_name": "import os\nos.open(p, os.O_RDONLY)\n"}


def _flagged(tmp_path, text):
    f = tmp_path / "src" / "zz_idiom.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return "file:src/zz_idiom.py" in gate.unrouted(tmp_path)


@pytest.mark.parametrize("name", sorted(IDIOMS))
def test_new_writer_idioms_are_flagged(tmp_path, name):
    assert _flagged(tmp_path, IDIOMS[name]), name


@pytest.mark.parametrize("name", sorted(NOT_FLAGGED))
def test_a_read_only_os_open_is_not_flagged(tmp_path, name):
    assert not _flagged(tmp_path, NOT_FLAGGED[name])


def test_the_unpinned_misses_are_now_exactly_the_named_residuals(tmp_path):
    from tests import test_verify_phase2_gatestage_r6_scan as r6
    missed = {k for k in r6.I if not r6._flagged(tmp_path, r6.I[k])}
    assert missed == r6.NAMED_BY_GENERIC_RESIDUAL, sorted(missed ^ r6.NAMED_BY_GENERIC_RESIDUAL)


def test_the_acquisition_base_directories_are_checked_for_a_swap_after_the_validation(tmp_path):
    from src.data import acquisition as A
    t = tmp_path
    (t / "data" / "acquired").mkdir(parents=True)
    (t / "docs").mkdir()
    target = t / "data" / "acquired" / "f.bin"

    def swap(path):
        import shutil
        shutil.rmtree(t / "data" / "acquired")
        os.symlink(t / "docs", t / "data" / "acquired")

    A._BEFORE_OPEN_HOOK = swap
    try:
        with pytest.raises(OSError):
            A.atomic_write_bytes(target, b"x")
    finally:
        A._BEFORE_OPEN_HOOK = None
    assert not list((t / "docs").rglob("f.bin"))


def test_the_notebook_script_record_names_the_etf_dataset_and_the_notebook_writer_has_a_locator():
    rec = gate_scripts.SCRIPTS["scripts/notebook_io.py"]
    assert "yahoo/equity_etf_daily" in rec["data_read"]
    assert "scripts/__init__.py" in gate_scripts.SCRIPTS and gate.unrouted() == [] and gate.stale() == []
    assert "file:scripts/notebook_io.py" in gate._BY_ID["writer.scripts"].locators


# ------------------------------------------------------------------------------------------------------------ CI tie: packaged CSVs and report writers to registry rows
PROVIDER_OF_CSV = {"finzdata_futures.csv": "finzdata/futures_contracts", "yahoo_futures.csv": "yahoo/futures_chart"}


def test_every_packaged_free_data_csv_is_tied_to_a_registry_row_declared_by_the_inventory():
    csvs = sorted(p.name for p in (ROOT / "src" / "assets" / "free_data").glob("*.csv"))
    assert csvs == sorted(PROVIDER_OF_CSV), "a new packaged CSV needs a registry row, a mapping here and a declared dataset in package.free_data_csv"
    declared = set(gate._BY_ID["package.free_data_csv"].datasets)
    for name in csvs:
        ds = PROVIDER_OF_CSV[name]
        assert ds in declared
        assert registry.get(*ds.split("/")) is not None
    d = S.staged_decision("package.free_data_csv")
    assert d.would_refuse and {r["dataset"] for r in d.refusals} == declared                      # redistribution is not granted for either row: the packaged CSVs would be refused at stage 5 (commit_time layer)


def test_the_report_writers_are_inventoried_scanned_and_refused_for_an_undeclared_scope():
    p = gate._BY_ID["writer.reports"]
    files = [loc[len("file:"):] for loc in p.locators if loc.startswith("file:") and loc.endswith(".py")]
    assert files and all((ROOT / f).is_file() for f in files)
    assert gate.unrouted() == []
    d = S.staged_decision("writer.reports")
    assert d.would_refuse and any("not declared" in r["reason"] for r in d.refusals)
    assert S.enforcement_coverage()["writer.reports"]["layer"] == "commit_time"


def test_the_coverage_table_counts_after_round_six():
    cov = S.enforcement_coverage()
    rep = S.report()
    refusing = {pid for pid, d in rep["decisions"].items() if d["would_refuse"]}
    no_runtime = sorted(p for p in refusing if cov[p]["layer"] != "runtime")
    assert len(rep["decisions"]) == 40 and len(refusing) == 25 and len(no_runtime) == 14
    assert {"route.storage_backup", "route.storage_backup_download"} <= refusing


# ------------------------------------------------------------------------------------------------------------ replacements for the retired cases (see tests/retired_gatestage6.txt)
def test_forty_paths_twenty_five_refuse_and_the_two_reclassified_routes_are_internal():
    ids = {p.id for p in gate.PATHS}
    assert len(ids) == 40 and gate.unrouted() == [] and gate.stale() == []
    refused = {i for i in ids if S.staged_decision(i).would_refuse}
    internal = {"route.lab_dynamic", "route.training_archive"}
    assert len(refused) == 25 and not refused & internal and all(S.GATE_CLASS[i] == "internal" for i in internal)
    assert refused == {i for i in ids if S.GATE_CLASS[i] == "export"}


def test_internal_workflows_other_than_the_backup_are_not_refused_and_the_destinations_are_untracked(live):
    c, a, _r = live
    for method, path, body in (("GET", "/api/ml/reports?id=nonexistent", None), ("POST", "/api/training/archive", {"id": "does-not-exist"}), ("GET", "/api/health/snapshots", None), ("POST", "/api/execsim/audit", {}),
                               ("POST", "/api/fundlab/signals", {}), ("POST", "/api/optionslab/surface", {}), ("POST", "/api/systemic/measure", {})):
        st, b = c.call(method, path, body)
        assert not refused(st, b), (path, st)
    ignored = subprocess.run(["git", "check-ignore", "data/user/backups", "data/user/training/_archive"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert ignored == ["data/user/backups", "data/user/training/_archive"]


def test_the_shadow_index_holds_the_exporting_routes_including_the_backup_download():
    inv = {loc[len("route:"):] for p in gate.PATHS for loc in p.locators if loc.startswith("route:") and not loc.startswith("route:dynamic:")}
    shadowed = {"/api/fund/pit/export", "/api/health/export", "/api/ml/delay-report", "/api/ml/report", "/api/ml/report-html", "/api/ml/report/build", "/api/ml/reports", "/api/options/snapshot", "/api/research/export",
                "/api/storage/backup", "/api/storage/backup-download", "/api/training/archive", "/api/viz/export"}
    assert set(gate._route_index()) == shadowed
    assert inv - shadowed == {"/api/storage/backups", "/api/health/verify-backup", "/api/health/report", "/api/health/snapshots"}


def test_the_former_documented_scan_misses_nbformat_and_zarr_save_are_detected_now():
    gate.ast_writes.cache_clear()
    assert gate._WRITER.search("import nbformat\nnbformat.write(nb,'f')\n") and gate._WRITER.search("import zarr\nzarr.save('a.zarr', arr)\n")
