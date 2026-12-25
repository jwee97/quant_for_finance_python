"""Gate stage 1/2 re-baseline (Phase II, licence gate staged enforcement). NEW file: it records, with the CURRENT correct behaviour, what older tests asserted under a superseded premise.
The older assertions are left untouched and carry RETIRED comments pointing here. Superseded premises, all in the direction of a stricter or more accurate gate:
  * os.rename IS a writer (ledger: 29 of 103 idioms missed, not 30);
  * the shadow hook runs AFTER the handler accepted the request (a rejected request is not an export attempt) and does not record read-only listings (route.health_report, route.health_snapshots: internal_display);
  * /api/viz/export (Wave 8) is an inventoried derived-result export route; scripts/run_inference_simulations.py (Wave 3) is an inventoried script writer;
  * the S14.0.27 amendment is APPLIED (docs/spec_amendments.md A-001), no longer 'NOT applied'.
Synthetic only; no network."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.dataplatform import gate, registry
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_wave1c_gate import WRITERS, found_writer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean_log():
    gate.LOG.clear()
    yield
    gate.LOG.clear()


def http(running, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(running.url.rstrip("/") + path, data=data, method=method, headers={"X-Token": running.token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


# ----------------------------------------------------------------------------------------------------------- (1) the writer ledger with os.rename found
# RETIRED (gate stage round 2, Dec 25): the 29-of-103 miss count no longer holds after the round-2 widening. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_corrected_ledger_os_rename_is_found_and_exactly_29_of_103_remain_missed(tmp_path):
    ledger = {s: (True if s == "os.rename(a, b)" else e) for s, e in WRITERS}
    got = {s: found_writer(tmp_path, 5000 + i, s) for i, (s, _) in enumerate(WRITERS)}
    assert [s for s in ledger if got[s] != ledger[s]] == []
    assert len(ledger) == 103 and sum(not v for v in got.values()) == 29


def test_corrected_pin_os_rename_is_found(tmp_path):
    assert found_writer(tmp_path, 5900, "os.rename(a, b)")
    assert found_writer(tmp_path, 5901, "pd.ExcelWriter('x.xlsx')")


# ----------------------------------------------------------------------------------------------------------- (2) the Wave 3 / Wave 8 writers have real operation mappings
def test_scan_has_no_unrouted_and_no_stale_locator():
    assert gate.unrouted() == [] and gate.stale() == []


def test_viz_export_route_is_a_derived_result_export_with_a_real_mapping():
    p = gate.get_path("route.viz_export")
    assert "route:/api/viz/export" in p.locators and p.operations == ("derived_outputs",) and p.datasets == ()
    assert gate.ROUTE_CLASS["route.viz_export"] == "derived_result_export" and gate.owner_operations_of("route.viz_export") == ("derived_result_export",)
    assert gate._route_index()["/api/viz/export"] == "route.viz_export"
    d = gate.check_path("route.viz_export", None, "shadow")
    assert d.would_refuse and d.effective_allowed                                      # scope undeclared = unknown = denied if enforced; shadow changes nothing
    assert gate.check_path("route.viz_export", None, "enforce").effective_allowed is False


def test_other_viz_routes_are_not_export_routes():
    for r in ("/api/viz/render", "/api/viz/validate", "/api/viz/prove", "/api/viz/reproduce"):
        assert r not in gate._route_index()
        assert gate.shadow_route(r) is None


def test_inference_simulation_script_is_in_the_script_writer_entry():
    p = gate.get_path("writer.scripts")
    assert "file:scripts/run_inference_simulations.py" in p.locators and set(p.operations) == {"derived_outputs", "redistribution"}


def test_every_owner_operation_has_a_registry_mapping_and_every_export_class_is_one_of_the_owners_four():
    assert set(registry.OWNER_OPERATION_MAP) == set(registry.OWNER_OPERATIONS) and len(registry.OWNER_OPERATIONS) == 11
    assert set(gate.ROUTE_CLASS.values()) <= set(gate.EXPORT_CLASSES)
    for rid in gate.ROUTE_CLASS:
        assert gate.owner_operations_of(rid), rid


# ----------------------------------------------------------------------------------------------------------- (3) shadow route coverage under the current premise
SHADOWED = {"/api/fund/pit/export", "/api/health/export", "/api/ml/delay-report", "/api/ml/report", "/api/ml/report-html", "/api/ml/report/build", "/api/ml/reports", "/api/options/snapshot",
            "/api/research/export", "/api/storage/backup", "/api/training/archive", "/api/viz/export"}


def test_shadow_index_is_exactly_the_exporting_routes_and_four_documented_routes_do_not_export():
    inv = {loc[len("route:"):] for p in gate.PATHS for loc in p.locators if loc.startswith("route:") and not loc.startswith("route:dynamic:")}
    assert set(gate._route_index()) == SHADOWED
    assert inv - SHADOWED == {"/api/storage/backups", "/api/health/verify-backup", "/api/health/report", "/api/health/snapshots"}
    for rid in ("route.storage_backups_list", "route.health_verify_backup", "route.health_report", "route.health_snapshots"):
        assert gate.get_path(rid).owner_decision_open is False


def test_enforce_in_the_environment_changes_nothing_on_any_route_and_listings_are_not_logged(app, monkeypatch):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    try:
        monkeypatch.delenv(gate.MODE_ENV, raising=False)
        base = {p: http(running, "GET", p) for p in ("/api/health/snapshots", "/api/ml/reports", "/api/storage/backups")}
        monkeypatch.setenv(gate.MODE_ENV, "enforce")
        gate.LOG.clear()
        enforced = {p: http(running, "GET", p) for p in base}
        assert {p: v[0] for p, v in base.items()} == {p: v[0] for p, v in enforced.items()}
        assert all(v[0] != 403 and b"licence" not in v[1].lower() for v in enforced.values())
        logged = gate.LOG.entries()
        assert {e["mode"] for e in logged} <= {"shadow"}                                                    # whatever was logged was evaluated in shadow, never enforce
        assert not {"route.health_snapshots", "route.storage_backups_list"} & {e["path_id"] for e in logged}   # read-only listings are not export attempts
        assert all(e["would_refuse"] for e in logged)
        assert gate.shadow_route("/api/viz/export", gate.ShadowLog()).mode == "shadow"                       # a direct call is shadow too, under QL_DATAPLATFORM_GATE_MODE=enforce
    finally:
        running.stop()


def test_a_rejected_post_is_not_logged_as_an_export_attempt(app):  # noqa: F811
    """Current premise (W1E-B1): the hook runs after the handler accepted the request; a 4xx/5xx response is not an export."""
    running = server.start(app, "127.0.0.1", 0)
    try:
        status, _ = http(running, "POST", "/api/research/export", {"nonsense": True})
        logged = any(e["path_id"] == "route.research_export" for e in gate.LOG.entries())
        assert logged == (status == 200)
    finally:
        running.stop()


def test_the_data_health_listing_does_not_make_the_gate_card_non_empty(app):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    try:
        http(running, "GET", "/api/health/snapshots")
        assert gate.LOG.entries() == []
    finally:
        running.stop()


# ----------------------------------------------------------------------------------------------------------- (4) the amendment is applied (A-001), the originally drafted text is still quoted in the readiness document
def test_exploratory_amendment_is_applied_and_original_draft_is_quoted_verbatim_in_the_readiness_document():
    kl = (ROOT / "KNOWN_LIMITATIONS.md").read_text()
    doc = (ROOT / "PHASE_II_WAVE1_READINESS.md").read_text()
    m = re.search(r'Originally proposed amendment: "(.+?)"\n', kl)
    assert m and m.group(1) in doc
    assert "A-001" in (ROOT / "docs" / "spec_amendments.md").read_text() and "APPLIED to MASTER_SPEC.md" in kl


# ----------------------------------------------------------------------------------------------------------- (5) corrected D1 pin: snapshot taken AFTER `import src`
def test_corrected_pin_available_backends_does_not_modify_the_process_environment():
    import subprocess
    import sys
    code = "import os, json; import src; b = dict(os.environ); from src.distributed.executor import available_backends as a; a(); print(json.dumps(sorted(set(os.environ) - set(b))))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}, timeout=300).stdout.strip()
    assert json.loads(out) == []
