"""Gate stage round 5 (Phase II, licence gate staged enforcement). NEW file, implementer-written: NOT independent verification, activates nothing (no config/gate_activation.json is committed; the synthetic activation
records live in temp git repositories reached through ``gate_testing.use_root``). It holds the fail-closed behaviour, the replacements for tests retired in round 5 and the new mechanism checks."""
from __future__ import annotations

import http.client
import inspect
import json
import os
import re
import subprocess
import threading
from pathlib import Path

import pytest

from src.data import acquisition as A
from src.dataplatform import gate, gate_stages as S, gate_scripts as GS, gate_testing, registry
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r5_enforce import Client, make_activated_tree

ROOT = Path(__file__).resolve().parents[1]
EXPORT_URLS = [("GET", "/api/ml/delay-report"), ("GET", "/api/ml/report"), ("GET", "/api/ml/report-html"), ("POST", "/api/fund/pit/export"), ("POST", "/api/health/export"), ("POST", "/api/ml/report/build"),
               ("POST", "/api/options/snapshot"), ("POST", "/api/research/export"), ("POST", "/api/viz/export")]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """The module-level gate state (shadow log, activation cache, mode variable) never leaks between tests (order-dependent browser failures came from the global LOG)."""
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear()
    gate._LAST_GOOD.clear()
    gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear()
    gate._LAST_GOOD.clear()
    gate.LOG.clear()


@pytest.fixture()
def tree(tmp_path):
    make_activated_tree(tmp_path)
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "activation_record"
        yield tmp_path


def _refused(status, body):
    return status == 403 and json.loads(body).get("code") == "licence_refused"


@pytest.fixture()
def live(app):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    try:
        yield Client(running), app
    finally:
        running.stop()


# ------------------------------------------------------------------------------------------------------------ the mode, valid and invalid records
def test_a_valid_record_enforces_and_neither_environment_nor_arguments_can_lower_it(tree, monkeypatch):
    assert gate.current_mode({gate.MODE_ENV: "shadow"})["mode"] == "enforce"
    for kw in (dict(mode="shadow"), dict(root=tree.parent), dict(mode="shadow", root="/nonexistent")):
        with pytest.raises(registry.LicenceError):
            gate.guard("route.health_export", log=gate.ShadowLog(), **kw)
    with pytest.raises(gate.GateError):
        gate.current_mode({gate.MODE_ENV: "off"})


@pytest.mark.parametrize("how", ["truncated", "empty", "future_date", "stale_digest", "report_deleted", "extra_field", "garbage"])
def test_a_present_but_invalid_record_fails_closed_for_exports_and_audits(tmp_path, monkeypatch, how):
    from tests.test_verify_phase2_gatestage_r5_enforce import _break
    audit = tmp_path / "audit.jsonl"
    tree_ = tmp_path / "t"
    tree_.mkdir()
    make_activated_tree(tree_)
    _break(tree_, how)
    monkeypatch.setenv(gate.AUDIT_ENV, str(audit))
    with gate_testing.use_root(tree_):
        m = gate.current_mode()
        assert m["mode"] == "enforce" and m["source"] == "activation_record_invalid" and m["refuse_exports"] is True
        with pytest.raises(registry.LicenceError, match="re-verify"):
            gate.guard("route.health_export", ("simulated/fundamentals",))                               # even a dataset with a derived-output right is refused while the record is invalid
        assert gate.guard("writer.state", log=gate.ShadowLog()).effective_allowed                         # internal workflows continue
    rows = [json.loads(x) for x in audit.read_text().splitlines()]
    assert any(r.get("event") == "activation_record_invalid" and "re-verify" in r["message"] for r in rows)


def test_a_missing_git_directory_validates_by_recorded_commit_and_report_digest(tmp_path):
    import shutil
    make_activated_tree(tmp_path)
    shutil.rmtree(tmp_path / ".git")
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "activation_record"                                      # the Docker image has no .git: ancestry is not checkable, the digest and Verifier line are
        (tmp_path / "report.md").write_text("Verifier: r5-verifier\nno digest\n")
        gate._ACTIVATION_CACHE.clear()
        assert gate.current_mode()["source"] == "activation_record_invalid"


def test_a_mapping_edit_after_activation_fails_closed_and_audits_instead_of_switching_the_gate_off(tree, monkeypatch, tmp_path):
    monkeypatch.setenv(gate.AUDIT_ENV, str(tmp_path / "a.jsonl"))
    monkeypatch.setitem(registry.OWNER_OPERATION_MAP, "retention", registry.OWNER_OPERATION_MAP["retention"] + ("redistribution",))
    gate._ACTIVATION_CACHE.clear()
    assert gate.current_mode()["source"] == "activation_record_invalid"
    with pytest.raises(registry.LicenceError):
        gate.guard("route.health_export")
    assert "mapping_digest" in (tmp_path / "a.jsonl").read_text()


def test_a_transient_git_failure_keeps_the_last_validated_decision(tree, monkeypatch):
    assert gate.current_mode()["source"] == "activation_record"
    gate._ACTIVATION_CACHE.clear()
    monkeypatch.setattr(S, "_git", lambda root, *a: (_ for _ in ()).throw(S.GitFailure("fork failed")))
    m = gate.current_mode()
    assert m["source"] == "activation_record" and m["mode"] == "enforce"
    (tree / "config" / "gate_activation.json").write_text("{")                                           # a CHANGED record is not covered by the last good decision
    gate._ACTIVATION_CACHE.clear()
    assert gate.current_mode()["source"] == "activation_record_invalid"


def test_the_production_gate_has_no_root_or_mode_override_in_its_signatures_that_lowers_it():
    for fn in (gate.guard, gate.current_mode, gate.check_path):
        assert not set(inspect.signature(fn).parameters) & {"override", "force", "operator", "allow", "bypass"}
    users = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py") if re.search(r"import gate_testing|gate_testing import|from \. import[^\n]*gate_testing", p.read_text(errors="ignore")) and p.name != "gate_testing.py"]
    assert users == []                                                                                   # no production code imports the test helper


# ------------------------------------------------------------------------------------------------------------ routes over real HTTP
@pytest.mark.parametrize("method,path", EXPORT_URLS)
def test_every_export_url_is_refused_403_with_nothing_written(tree, live, method, path):
    c, app_ = live
    before = sorted(str(p) for p in app_.root.rglob("*") if p.is_file() and "logs" not in p.parts)
    st, body = c.call(method, path, {} if method == "POST" else None)
    assert _refused(st, body), (st, body[:160])
    assert sorted(str(p) for p in app_.root.rglob("*") if p.is_file() and "logs" not in p.parts) == before


@pytest.mark.parametrize("headers", [{"X-HTTP-Method-Override": "GET"}, {"X-Forwarded-For": "127.0.0.1"}, {"X-Original-URL": "/api/health/snapshots"}, {"Range": "bytes=0-10"}, {"Origin": "http://127.0.0.1"}])
def test_headers_cannot_bypass_the_guard(tree, live, headers):
    c, _ = live
    assert _refused(*c.call("POST", "/api/health/export", {}, headers))
    assert _refused(*c.call("GET", "/api/ml/report", None, headers))


def test_concurrent_requests_are_all_refused(tree, live):
    c, _ = live
    codes = []
    lock = threading.Lock()

    def work():
        for method, path in (("POST", "/api/health/export"), ("GET", "/api/ml/report"), ("POST", "/api/viz/export")):
            st, _b = c.call(method, path, {} if method == "POST" else None)
            with lock:
                codes.append(st)

    ts = [threading.Thread(target=work) for _ in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert set(codes) == {403} and len(codes) == 36


def test_internal_workflows_are_not_refused_listing_archive_backup_labs(tree, live):
    c, _ = live
    for method, path, body in (("GET", "/api/ml/reports?id=nonexistent", None), ("POST", "/api/training/archive", {"id": "does-not-exist"}), ("POST", "/api/storage/backup", {}), ("GET", "/api/health/snapshots", None),
                               ("POST", "/api/execsim/audit", {})):
        st, b = c.call(method, path, body)
        assert not _refused(st, b), (path, st)
    ignored = subprocess.run(["git", "check-ignore", "data/user/backups", "data/user/training/_archive"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert ignored == ["data/user/backups", "data/user/training/_archive"]                               # the internal classification rests on these destinations being untracked


def test_a_planted_uninventoried_export_route_is_refused_at_runtime_and_at_start(tree, live):
    c, app_ = live
    app_.extra_get["/api/zz/export"] = lambda q=None: {"text": "a,b"}
    app_.extra_post["/api/zz/pdf-download"] = lambda b=None: {"text": "x"}
    app_.extra_post["/api/zz/compute"] = lambda b=None: {"ok": True}
    assert _refused(*c.call("GET", "/api/zz/export"))
    assert _refused(*c.call("POST", "/api/zz/pdf-download", {}))
    assert not _refused(*c.call("POST", "/api/zz/compute", {}))                                          # not export-like: served
    assert gate.check_registered_routes(["/api/zz/export", "/api/zz/pdf-download", "/api/zz/compute", "/api/health/export", "/api/docs/some-report"]) == ["/api/zz/export", "/api/zz/pdf-download"]
    with pytest.raises(gate.GateError, match="/api/zz/export"):
        server.start(app_, "127.0.0.1", 0)


def test_no_registered_route_of_the_real_application_is_an_uninventoried_export(app):  # noqa: F811
    assert gate.check_registered_routes([*app.extra_get, *app.extra_post]) == []


def test_a_route_with_a_server_side_dataset_resolver_can_export_derived_outputs_and_others_cannot(tree, monkeypatch):
    monkeypatch.setitem(gate._ROUTE_DATASETS, "/api/viz/export", lambda request: ["simulated/fundamentals"])
    gate.route_precheck("/api/viz/export")                                                               # derived-output right 'yes': allowed
    monkeypatch.setitem(gate._ROUTE_DATASETS, "/api/viz/export", lambda request: ["binance/open_interest"])
    with pytest.raises(registry.LicenceError):
        gate.route_precheck("/api/viz/export")                                                           # unknown rights: refused
    monkeypatch.setitem(gate._ROUTE_DATASETS, "/api/viz/export", lambda request: (_ for _ in ()).throw(RuntimeError("no lineage")))
    with pytest.raises(registry.LicenceError):
        gate.route_precheck("/api/viz/export")                                                           # scope undeterminable: unknown is denied
    assert "datasets" in inspect.signature(gate.route_precheck).parameters and "datasets" in inspect.signature(gate.route_guard).parameters


def test_a_client_supplied_dataset_claim_is_never_read(tree, live):
    c, _ = live
    st, body = c.call("POST", "/api/viz/export", {"datasets": ["simulated/fundamentals"]})
    assert _refused(st, body)


# ------------------------------------------------------------------------------------------------------------ enforcement coverage is stated, not implied
def test_enforcement_coverage_names_runtime_commit_time_and_unenforced_paths():
    cov = S.enforcement_coverage()
    assert set(cov) == {p.id for p in gate.PATHS}
    assert {v["layer"] for v in cov.values()} <= {"runtime", "commit_time", "none"}
    refusing = [pid for pid, d in S.report()["decisions"].items() if d["would_refuse"]]
    for pid in refusing:
        assert cov[pid]["layer"] != "" and cov[pid]["why"], pid
    assert all(cov[p.id]["layer"] == "runtime" for p in gate.PATHS if p.kind == "route" and S.staged_decision(p.id).would_refuse)
    doc = (ROOT / "docs" / "data_platform.md").read_text()
    assert all(pid in doc for pid in refusing if cov[pid]["layer"] != "runtime")


# ------------------------------------------------------------------------------------------------------------ validator, acquisition, records
@pytest.mark.parametrize("v", ["gate-stage-implementer", "GATE-STAGE-IMPLEMENTER", " gate stage implementer ", "gate_stage_implementer"])
def test_ascii_spellings_of_the_implementer_still_fold_to_it(v):
    assert S._norm_identity(v) == S._norm_identity("gate-stage-implementer")


@pytest.mark.parametrize("v", ["\u0261ate-stage-implementer", "gate-stage-imp\u0142ementer", "\uff47ate-stage-implementer", "gate\u200b-stage-implementer", "g\u0430te-stage-implementer", "r5-verifier\u00e9"])
def test_any_non_ascii_verifier_name_is_refused(v):
    with pytest.raises(S.GateStageError):
        S._norm_identity(v)


def test_the_atomic_writers_survive_a_swap_race_between_check_and_write(tmp_path):
    raw = tmp_path / "data" / "raw" / "macro"
    raw.mkdir(parents=True)
    d = A.acquisition_dir(tmp_path, "macro")
    d.mkdir(parents=True)

    def swap(path):
        os.rmdir(d)
        os.symlink(raw, d)

    A._BEFORE_OPEN_HOOK = swap
    try:
        with pytest.raises(OSError):
            A.atomic_write_bytes(d / "X.csv", b"x")
    finally:
        A._BEFORE_OPEN_HOOK = None
    assert not (raw / "X.csv").exists() and list(raw.iterdir()) == []
    A.atomic_write_bytes(tmp_path / "data" / "acquired" / "ok" / "Y.csv", b"y")
    assert (tmp_path / "data" / "acquired" / "ok" / "Y.csv").read_bytes() == b"y"


def test_the_exchange_and_foundation_records_state_what_they_read_and_must_not_be_run_blindly():
    r = GS.SCRIPTS["scripts/verify_exchanges.py"]
    assert r["data_read"] and "tests/fixtures/exchanges" in " ".join(r["writes"])
    f = GS.SCRIPTS["experiments/stage34_foundation.py"]
    assert f["downloads"] and "owner approval" in (f["acquisition"] + f["note"]).lower() and all(w in (f["acquisition"] + f["note"]).lower() for w in ("identity", "checksum", "cutoff"))


def test_every_scripts_py_has_a_record_and_none_is_marked_independently_verified():
    files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").glob("*.py") if p.name != "__init__.py")
    assert [f for f in files if f not in GS.SCRIPTS] == [] and len(GS.SCRIPTS) >= 87
    assert all(r["independently_verified"] is False for r in GS.SCRIPTS.values())
    assert all(r["acquisition"] not in ("", "none") for r in GS.SCRIPTS.values() if r["downloads"])


def test_the_gate_report_lists_the_script_records_in_the_inventory():
    inv = json.loads((ROOT / "reports" / "data_raw_inventory.json").read_text())
    assert len(inv["script_mappings"]) == len(GS.SCRIPTS) >= 87


def test_the_stray_leak_helper_modules_are_not_collected_as_tests():
    stray = sorted(p.name for p in (ROOT / "tests").glob("gate_*.py"))
    assert stray and not [n for n in stray if n.startswith("test_") or n.endswith("_test.py")]            # pytest's default python_files are test_*.py and *_test.py: these helpers are run by name from their parent tests only


def test_when_an_activation_record_exists_its_report_names_every_path_that_is_not_runtime_enforced():
    f = ROOT / S.ACTIVATION_FILE
    if not f.exists():
        pytest.skip("no activation record in this repository (stage 5 has not happened): nothing to check")
    rec = json.loads(f.read_text())
    report = (ROOT / rec["verification_report"]).read_text()
    missing = [pid for pid, v in S.enforcement_coverage().items() if v["layer"] == "commit_time" and S.staged_decision(pid).would_refuse and pid not in report]
    assert missing == [], f"the stage-5 verification report must name {missing}"


# ------------------------------------------------------------------------------------------------------------ replacements for tests retired because round 5 reclassified three routes and the labs as internal
INTERNAL_RECLASSIFIED = {"route.lab_dynamic", "route.storage_backup", "route.training_archive"}


def test_thirty_nine_paths_twenty_three_refuse_and_the_three_reclassified_routes_are_internal():
    ids = {p.id for p in gate.PATHS}
    assert len(ids) == 39
    refused = {i for i in ids if S.staged_decision(i).would_refuse}
    assert len(refused) == 23 and not refused & INTERNAL_RECLASSIFIED
    assert all(S.GATE_CLASS[i] == "internal" for i in INTERNAL_RECLASSIFIED)
    assert refused == {i for i in ids if S.GATE_CLASS[i] == "export"}


def test_export_paths_with_undeclared_scope_are_denied_and_a_declared_scope_cannot_be_narrowed():
    for pid in ("route.viz_export", "route.research_export", "writer.reports", "writer.scripts", "client.download"):
        d = S.staged_decision(pid)
        assert S.GATE_CLASS[pid] == "export" and d.would_refuse and not d.internal_unscoped, pid
    for p in gate.PATHS:
        if S.GATE_CLASS[p.id] == "export":
            assert S.staged_decision(p.id).would_refuse is True, p.id
            assert S.staged_decision(p.id, ("nonexistent/ds",)).would_refuse is True, p.id


def test_the_documented_scan_misses_are_detected_now_or_still_documented():
    import importlib.util
    spec = importlib.util.spec_from_file_location("r4scan", ROOT / "tests" / "test_verify_phase2_gatestage_r4_scan.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    closed = {"aiohttp_post", "cv2_imwrite", "h5py", "h5py_a", "pyarrow_fs", "requests_session_post", "safetensors", "xml_tree_write"}
    for name, snippet in m.MISSED_DOCUMENTED.items():
        gate.ast_writes.cache_clear()
        assert bool(gate._WRITER.search(snippet)) == (name in closed), name
    assert m.documented("alias", "getattr", "unlisted", "csv.writer", "run time", "built string", "assembled", "unrecognisably", "not recognisably")
