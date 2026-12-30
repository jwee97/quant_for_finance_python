"""Gate stage round 4 (Phase II, licence gate staged enforcement). NEW file. Implementer-written: it is NOT independent verification and activates nothing (no config/gate_activation.json is committed;
the synthetic activation records live in temp directories). It holds (1) the enforcement wiring tested in BOTH modes, (2) replacements for the older tests retired in round 4, and (3) the per-script record
coverage and the Q5 routing checks."""
from __future__ import annotations

import datetime
import inspect
import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.dataplatform import gate, registry
from src.dataplatform import gate_scripts as GS
from src.dataplatform import gate_stages as S
from src.webapp import server
from tests.test_data_health import app  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
TODAY = datetime.date(2026, 12, 25)


def _run(tmp, *a):
    return subprocess.run(a, cwd=tmp, capture_output=True, text=True, check=True).stdout.strip()


def _commit(tmp, msg="c"):
    _run(tmp, "git", "add", "-A")
    _run(tmp, "git", "-c", "user.email=a@b.c", "-c", "user.name=v", "commit", "-qm", msg)
    return _run(tmp, "git", "rev-parse", "HEAD")


def _activated_tree(tmp, digest=None):
    """A scratch git repository with a verification report and a synthetic activation record (never the real tree)."""
    _run(tmp, "git", "init", "-q", "-b", "main")
    (tmp / "seed.txt").write_text("seed")
    _commit(tmp, "base")
    (tmp / "report.md").write_text(f"Stage 4 verification\nVerifier: stage-4-verifier\nmapping digest {S.mapping_digest()}\nSTAGE 4 PASS\n")
    head = _commit(tmp, "report")
    rec = {"activated_on": "2026-12-25", "commit": head, "mode": "enforce", "mapping_digest": digest or S.mapping_digest(), "independent_verifier": "stage-4-verifier",
           "verification_report": "report.md", "owner_approval_ref": "owner-msg-1"}
    (tmp / "config").mkdir()
    (tmp / "config" / "gate_activation.json").write_text(json.dumps(rec))
    return rec


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear()
    gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear()
    gate.LOG.clear()


# ----------------------------------------------------------------------------------------------------------------------- the mode is read from a VALIDATED activation record
def test_no_activation_record_means_shadow(tmp_path):
    m = gate.current_mode({}, root=tmp_path)
    assert m["mode"] == "shadow" and m["source"] == "default"
    assert not (ROOT / S.ACTIVATION_FILE).exists()                                                    # nothing is activated in this repository


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. These tests passed a caller-chosen root=, which round 5 ignores (V5-W1/W5), and expected a present-but-invalid record to mean shadow (V5-W2: it now fails closed); corrected tests use gate_testing.use_root in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_a_valid_record_makes_the_mode_enforce_and_the_environment_cannot_lower_it(tmp_path, monkeypatch):
    _activated_tree(tmp_path)
    m = gate.current_mode({}, root=tmp_path)
    assert m["mode"] == "enforce" and m["source"] == "activation_record" and m["activated_on"] == "2026-12-25"
    assert gate.current_mode({gate.MODE_ENV: "shadow"}, root=tmp_path)["mode"] == "enforce"            # an environment value never weakens an activated gate
    with pytest.raises(gate.GateError):
        gate.current_mode({gate.MODE_ENV: "off"}, root=tmp_path)


@pytest.mark.parametrize("break_it", ["digest", "garbage", "report_untracked", "verifier"])
# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. These tests passed a caller-chosen root=, which round 5 ignores (V5-W1/W5), and expected a present-but-invalid record to mean shadow (V5-W2: it now fails closed); corrected tests use gate_testing.use_root in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_an_invalid_record_leaves_the_gate_in_shadow(tmp_path, break_it):
    rec = _activated_tree(tmp_path, digest="0" * 64 if break_it == "digest" else None)
    f = tmp_path / "config" / "gate_activation.json"
    if break_it == "garbage":
        f.write_text("{not json")
    elif break_it == "verifier":
        f.write_text(json.dumps({**rec, "independent_verifier": "someone-else"}))
    elif break_it == "report_untracked":
        _run(tmp_path, "git", "rm", "-q", "--cached", "report.md")
    assert gate.current_mode({}, root=tmp_path)["mode"] == "shadow"


# ----------------------------------------------------------------------------------------------------------------------- enforce mode refuses, fail closed, no override
# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. These tests passed a caller-chosen root=, which round 5 ignores (V5-W1/W5), and expected a present-but-invalid record to mean shadow (V5-W2: it now fails closed); corrected tests use gate_testing.use_root in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_enforce_refuses_every_export_with_unknown_rights_and_raises(tmp_path):
    _activated_tree(tmp_path)
    exporting = [p.id for p in gate.PATHS if S.staged_decision(p.id).gate_class == "export" and S.staged_decision(p.id).would_refuse]
    assert len(exporting) >= 10
    for pid in exporting:
        with pytest.raises(registry.LicenceError):
            gate.guard(pid, None, None, gate.ShadowLog(), root=tmp_path)


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. These tests passed a caller-chosen root=, which round 5 ignores (V5-W1/W5), and expected a present-but-invalid record to mean shadow (V5-W2: it now fails closed); corrected tests use gate_testing.use_root in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_enforce_refuses_an_added_unknown_rights_dataset_on_an_otherwise_allowed_internal_path(tmp_path):
    _activated_tree(tmp_path)
    internal = [p.id for p in gate.PATHS if S.staged_decision(p.id).gate_class == "internal" and not S.staged_decision(p.id).would_refuse]
    assert internal
    for pid in internal[:3]:
        assert gate.guard(pid, None, None, gate.ShadowLog(), root=tmp_path).effective_allowed
    with pytest.raises(registry.LicenceError):
        gate.guard("writer.state", ("binance/open_interest",), None, gate.ShadowLog(), root=tmp_path)


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. These tests passed a caller-chosen root=, which round 5 ignores (V5-W1/W5), and expected a present-but-invalid record to mean shadow (V5-W2: it now fails closed); corrected tests use gate_testing.use_root in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_there_is_no_override_parameter_and_no_environment_override(tmp_path, monkeypatch):
    names = set(inspect.signature(gate.guard).parameters) | set(inspect.signature(gate.route_guard).parameters) | set(inspect.signature(S.staged_decision).parameters)
    assert not names & {"override", "force", "operator", "allow", "bypass", "operator_override"}
    _activated_tree(tmp_path)
    for env in ("QL_DATAPLATFORM_GATE_OVERRIDE", "QUANT_GATE_OVERRIDE", "QUANT_OPERATOR_OVERRIDE"):
        monkeypatch.setenv(env, "1")
    with pytest.raises(registry.LicenceError):
        gate.guard("route.fund_pit_export", None, None, gate.ShadowLog(), root=tmp_path)
    with pytest.raises(TypeError):
        gate.guard("route.fund_pit_export", None, None, gate.ShadowLog(), override=True)               # type: ignore[call-arg]


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. These tests passed a caller-chosen root=, which round 5 ignores (V5-W1/W5), and expected a present-but-invalid record to mean shadow (V5-W2: it now fails closed); corrected tests use gate_testing.use_root in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_enforce_fails_closed_when_the_stage_5_decision_cannot_be_computed(tmp_path, monkeypatch):
    _activated_tree(tmp_path)
    monkeypatch.setattr(S, "staged_decision", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(registry.LicenceError, match="could not be computed"):
        gate.guard("writer.reports", None, None, gate.ShadowLog(), root=tmp_path)


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. These tests passed a caller-chosen root=, which round 5 ignores (V5-W1/W5), and expected a present-but-invalid record to mean shadow (V5-W2: it now fails closed); corrected tests use gate_testing.use_root in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_route_guard_and_precheck_enforce_only_under_an_activation_record(tmp_path, monkeypatch):
    route = "/api/viz/export"
    gate.route_precheck(route, root=tmp_path)                                                         # shadow: nothing happens
    d = gate.route_guard(route, gate.ShadowLog(), root=tmp_path)
    assert d is not None and d.mode == "shadow"
    monkeypatch.setenv(gate.MODE_ENV, "enforce")                                                      # the environment alone never enforces a route
    assert gate.route_guard(route, gate.ShadowLog(), root=tmp_path).mode == "shadow"
    monkeypatch.delenv(gate.MODE_ENV)
    _activated_tree(tmp_path)
    with pytest.raises(registry.LicenceError):
        gate.route_precheck(route, root=tmp_path)
    with pytest.raises(registry.LicenceError):
        gate.route_guard(route, gate.ShadowLog(), root=tmp_path)
    assert gate.route_guard("/api/not/an/export", gate.ShadowLog(), root=tmp_path) is None


# ----------------------------------------------------------------------------------------------------------------------- shadow mode audits would-refuse decisions
def test_shadow_logs_would_refuse_to_the_audit_log_and_never_raises(tmp_path, monkeypatch):
    f = tmp_path / "audit.jsonl"
    monkeypatch.setenv(gate.AUDIT_ENV, str(f))
    monkeypatch.setenv("QUANT_OPERATOR_KEY", "s3cr3t-key-value")
    log = gate.ShadowLog()
    d = gate.guard("route.fund_pit_export", None, "shadow", log)
    assert d.mode == "shadow" and d.would_refuse and d.effective_allowed
    lines = [json.loads(x) for x in f.read_text().splitlines()]
    assert lines and lines[0]["path_id"] == "route.fund_pit_export" and lines[0]["would_refuse"] is True and lines[0]["mode"] == "shadow"
    assert "s3cr3t-key-value" not in f.read_text()                                                    # decisions only: no secret, no request body
    allowed = gate.guard("route.storage_backups_list", None, "shadow", log)                         # a decision that would not be refused is not audited
    assert not allowed.would_refuse and len(f.read_text().splitlines()) == len(lines)


# ----------------------------------------------------------------------------------------------------------------------- the web server: 403 under an activation record, unchanged without one
def _get(running, path):
    req = urllib.request.Request(running.url.rstrip("/") + path, headers={"X-Token": running.token})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. These tests passed a caller-chosen root=, which round 5 ignores (V5-W1/W5), and expected a present-but-invalid record to mean shadow (V5-W2: it now fails closed); corrected tests use gate_testing.use_root in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_server_answers_403_licence_refused_for_an_export_route_only_when_activated(app, monkeypatch):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    try:
        base = _get(running, "/api/ml/reports")[0]
        assert base != 403
        monkeypatch.setattr(gate, "_activation", lambda root=None: {"active": True, "record": {"activated_on": "2026-12-25", "commit": "a" * 40}})
        code, body = _get(running, "/api/ml/reports")
        assert code == 403 and json.loads(body)["code"] == "licence_refused"
        assert _get(running, "/api/health/snapshots")[0] != 403                                       # a read-only listing is not an export route
    finally:
        running.stop()


# ----------------------------------------------------------------------------------------------------------------------- replacements for the tests retired in round 4
def test_every_scripts_py_has_a_record_and_the_records_match_the_code():
    files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").glob("*.py") if p.name != "__init__.py")
    assert [f for f in files if f not in GS.SCRIPTS] == []
    loc = {l[5:] for p in gate.PATHS if p.id == "writer.scripts" for l in p.locators if l.startswith("file:")}
    assert {f for f in loc if f.startswith("scripts/")} <= set(GS.SCRIPTS)
    assert {f for f in loc if f.startswith(("experiments/", "benchmarks/"))} <= set(GS.SCRIPTS)
    for f, r in GS.SCRIPTS.items():
        assert (ROOT / f).is_file(), f
        assert r["implementer_reviewed"] is True and r["independently_verified"] is False, f
        if r["downloads"]:
            assert r["acquisition"] != "none", f
    assert GS.summary()["independently_verified"] == 0 and len(GS.SCRIPTS) >= 68


def test_the_data_acquiring_scripts_route_through_the_working_dir_helpers():
    import re
    bad = []
    for rel in ("src/framework/data.py", "experiments/stage15_macro.py", "experiments/stage28_text.py"):
        text = (ROOT / rel).read_text()
        if "working_dir(" not in text or re.search(r"""["']data["']\s*/\s*["']raw["']|data/raw""", text.replace("# ", "#")) and "working_dir(" not in text:
            bad.append(rel)
    assert bad == []


def test_a_complete_record_is_accepted_in_a_scratch_repository_and_a_report_without_the_verifier_line_is_not(tmp_path):
    rec = _activated_tree(tmp_path)
    assert S.validate_activation_record(rec, root=tmp_path, today=TODAY)["mode"] == "enforce"
    (tmp_path / "report.md").write_text(f"mapping digest {S.mapping_digest()}\n")
    head = _commit(tmp_path, "no verifier line")
    with pytest.raises(S.GateStageError, match="Verifier"):
        S.validate_activation_record({**rec, "commit": head}, root=tmp_path, today=TODAY)


def test_activation_state_is_read_by_the_gate_and_nothing_is_activated_in_this_repository():
    users = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py") if "activation_state" in p.read_text(errors="ignore"))
    assert users == ["src/dataplatform/gate.py", "src/dataplatform/gate_stages.py"]
    assert S.activation_state()["active"] is False and gate.current_mode({})["mode"] == "shadow"
    assert "route_guard(" in (ROOT / "src/webapp/server.py").read_text() and "route_precheck(" in (ROOT / "src/webapp/server.py").read_text()
    tracked = subprocess.run(["git", "ls-files", S.ACTIVATION_FILE], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert tracked == ""


def _calls(path):
    import ast
    tree = ast.parse((ROOT / path).read_text())
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            out.append((f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")) + "|" + ast.unparse(n)[:300])
    return out


NETWORK = ("urlopen", "urlretrieve", "YahooDownloader", "ensure_macro_raw", "ensure_alt_raw", "ensure_crypto_raw", "ensure_fomc_corpus", "from_pretrained", "yf.download", "yahoo_fetch", "download_all", "load_default_bundle")
LOCAL_ONLY = {"scripts/verify_windows_recovery.py"}                                                  # urlopen of http://127.0.0.1 (its own server)


def test_a_record_that_says_downloads_false_has_no_downloader_call_in_its_code():
    wrong = []
    for f, r in GS.SCRIPTS.items():
        if r["downloads"] or f in LOCAL_ONLY:
            continue
        calls = _calls(f)
        hit = [c for c in calls if any(k in c.split("|")[0] or c.split("|")[0] == k for k in NETWORK) and not ("load_default_bundle" in c and "with_macro=False" in c)]
        if hit:
            wrong.append((f, hit[0][:120]))
    assert wrong == []


def test_a_script_that_loads_the_default_bundle_with_macro_on_records_the_fred_read_and_the_download():
    bad = []
    for f, r in GS.SCRIPTS.items():
        for c in _calls(f):
            if c.split("|")[0] == "load_default_bundle" and "with_macro=False" not in c and not ("fred/macro_series_csv" in r["data_read"] and r["downloads"]):
                bad.append(f)
    assert bad == []


def test_every_script_exists_names_its_writes_and_is_not_marked_verified():
    assert all((ROOT / f).is_file() for f in GS.SCRIPTS) and GS.summary()["independently_verified"] == 0
    assert all(isinstance(r["writes"], tuple) for r in GS.SCRIPTS.values())


def test_only_the_dataplatform_report_and_the_server_use_the_gate_and_the_server_never_calls_guard_directly():
    callers = []
    for p in (ROOT / "src").rglob("*.py"):
        t = p.read_text(encoding="utf-8")
        if p.relative_to(ROOT).as_posix() != gate.SELF and ("dataplatform.gate" in t or "dataplatform import gate" in t):
            callers.append(p.relative_to(ROOT).as_posix())
    assert callers == ["src/webapp/dataplatform_api.py", "src/webapp/server.py"]
    server_src = (ROOT / "src" / "webapp" / "server.py").read_text(encoding="utf-8")
    assert server_src.count("licence_gate.route_precheck(") == 2 and server_src.count("licence_gate.route_guard(") == 2 and "licence_gate.guard(" not in server_src
