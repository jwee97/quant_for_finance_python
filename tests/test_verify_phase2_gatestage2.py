"""Gate-stage round 2 (V2-G-*, V2-I*, V2-L*): corrected tests that replace the retired older ones. Written by the IMPLEMENTER: NOT an independent verification. The older tests keep their assertions and carry RETIRED comments."""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.dataplatform import gate
from src.dataplatform import gate_stages as S
from src.webapp import authz as Z  # noqa: F401
from src.webapp import labauth as LA
from tests import test_verify_phase2_gatestage_r2_scan as R2
from tests import test_verify_phase2_wave1b_gate as W1B
from tests.signedtoken_util import Http
from tests.test_signedtoken_route import env, live  # noqa: F401  (fixtures)
from tests.test_verify_phase2_labauth_r2_adversarial import _champion_register_and_commit, rt  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ writer scan (V2-G-W, V2-G-S)
def test_every_planted_writer_group_is_now_found_and_the_clean_controls_stay_unflagged():
    missed = [k for g in R2.MISSED.values() for k, v in g.items() if not gate._WRITER.search(v)]
    assert missed == []
    assert [k for k, v in R2.CLEAN.items() if gate._WRITER.search(v)] == []
    assert [k for k, v in R2.DETECTED.items() if not gate._WRITER.search(v)] == []


@pytest.mark.parametrize("snippet,expected", [
    ("from shutil import copyfile as cp2\ncp2(a, b)\n", True),
    ("import shutil as sh\nsh.move(a, b)\n", True),
    ("import polars as pl\npl.DataFrame().write_parquet('x')\n", True),
    ("import duckdb\nduckdb.connect('x.db')\n", True),
    ("import duckdb\nduckdb.connect(':memory:')\n", False),
    ("import duckdb\nc = duckdb.connect()\nc.execute(\"COPY t TO 'x.csv'\")\n", True),
    ("from pathlib import Path\nPath('a').rename('b')\n", True),
    ("import logging\nlogging.FileHandler('x.log')\n", True),
    ("import subprocess\nsubprocess.run(['curl', '-o', 'x', 'http://h'])\n", True),
    ("import subprocess\nsubprocess.run(['git', 'push'])\n", True),
    ("import subprocess\nsubprocess.run(['ls'])\n", False),
    ("import requests\nrequests.post('http://h', data=b'x')\n", True),
    ("import requests\nrequests.get('http://h')\n", False),
    ("import tempfile\ntempfile.mkstemp()\n", True),
    ("mode = 'w'\nopen('x', mode)\n", True),
    ("df.rename(columns={'a': 'b'})\ns.replace('a', 'b')\nimport io\nio.StringIO().write('x')\nopen('x').read()\n", False),
    ("x = pd.Series([1]).rename('a')\n", False),
])
def test_ast_scan_resolves_aliases_and_keeps_clean_controls_clean(snippet, expected):
    gate.ast_writes.cache_clear()
    assert gate.ast_writes(snippet) is expected


def test_the_residual_blind_spots_are_documented_and_not_empty():
    assert len(gate.RESIDUAL_BLIND_SPOTS) >= 5 and all(isinstance(x, str) and x for x in gate.RESIDUAL_BLIND_SPOTS)


def test_scan_covers_every_python_tree_that_can_write_relative():
    seen = gate.scan()
    assert {"file:experiments/context.py", "file:benchmarks/fundamentals_perf.py", "file:src/utils/logging.py"} <= seen
    assert {s for s, _ in gate.SCAN_ROOTS} >= {"src", "scripts", "experiments", "benchmarks", ""}
    assert gate.unrouted() == [] and gate.stale() == [] and len(gate.PATHS) == 39


def test_the_logging_file_handler_is_an_internal_log_not_provider_data():
    p = next(p for p in gate.PATHS if "file:src/utils/logging.py" in p.locators)
    assert p.id == "writer.append_logs" and S.GATE_CLASS[p.id] == "internal"


# ------------------------------------------------------------------ mutation controls on a tree that also holds experiments/ and benchmarks/
@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("tree2") / "r"
    root.mkdir()
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    for d in ("src", "scripts", "experiments", "benchmarks"):
        shutil.copytree(ROOT / d, root / d, ignore=ign)
    for f in ROOT.glob("*.py"):
        shutil.copy(f, root / f.name)
    shutil.copy(ROOT / "pyproject.toml", root / "pyproject.toml")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "metadata").mkdir(parents=True)
    for p in (ROOT / "data" / "raw").iterdir():
        (root / "data" / "raw" / p.name).mkdir() if p.is_dir() else (root / "data" / "raw" / p.name).write_text("x")
    return root


@pytest.mark.parametrize("name", sorted(W1B.PLANTS))
def test_mutation_control_planted_writer_route_script_or_client_makes_the_scan_fail(tree, name):
    rel, text, loc = W1B.PLANTS[name]
    f = tree / rel
    original = f.read_text() if f.exists() else None
    try:
        f.write_text(original + '\nR = "/api/health/zzplanted-report"\n' if text is None else text)
        assert loc in gate.unrouted(tree), name
        assert loc not in gate.inventory_locators()
    finally:
        f.write_text(original) if original is not None else f.unlink()
    assert gate.unrouted(tree) == [] and gate.stale(tree) == []


def test_mutation_control_a_new_writer_in_experiments_and_benchmarks_and_a_subfolder_is_unrouted(tree):
    plants = {"experiments/zz_plant.py": "file:experiments/zz_plant.py", "benchmarks/zz_plant.py": "file:benchmarks/zz_plant.py", "scripts/sub/zz_plant.py": "file:scripts/sub/zz_plant.py", "zz_top_plant.py": "file:zz_top_plant.py"}
    for rel, loc in plants.items():
        f = tree / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("import polars as pl\npl.DataFrame().write_csv('x')\n")
        try:
            assert loc in gate.unrouted(tree), rel
        finally:
            f.unlink()
    shutil.rmtree(tree / "scripts" / "sub", ignore_errors=True)
    assert gate.unrouted(tree) == []


def test_stale_detection_when_an_inventoried_file_disappears(tree):
    victim = tree / "scripts" / "tracker.py"
    keep = victim.read_text()
    victim.unlink()
    try:
        assert "file:scripts/tracker.py" in gate.stale(tree)
    finally:
        victim.write_text(keep)
    assert gate.stale(tree) == []


# ------------------------------------------------------------------ datasets are a floor (V2-G-D1)
def test_declared_datasets_are_a_floor_in_both_checks_and_a_caller_can_only_add_scope():
    p = next(p for p in gate.PATHS if p.id == "data.committed_etf_csv")
    assert p.datasets and gate.floor_datasets(p, ("simulated/fundamentals",)) == tuple(p.datasets) + ("simulated/fundamentals",)
    assert gate.floor_datasets(p, tuple(p.datasets)) == tuple(p.datasets)                                 # order preserved, no duplicate
    assert gate.floor_datasets(p, None) == tuple(p.datasets) and gate.floor_datasets(p, ()) == tuple(p.datasets)
    assert S.staged_decision("data.committed_etf_csv", ("simulated/fundamentals",)).would_refuse is True
    assert S.staged_decision("data.committed_etf_csv", ()).would_refuse == S.staged_decision("data.committed_etf_csv").would_refuse
    d = gate.check_path("data.committed_etf_csv", ("simulated/fundamentals",), mode="enforce")
    assert d.effective_allowed is False and d.would_refuse is True


# ------------------------------------------------------------------ activation validator (V2-G-A1..A3)
def _head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _rec(**kw):
    rec = {"activated_on": "2026-12-25", "commit": _head(), "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": "stage-4-verifier",
           "verification_report": "docs/data_raw_inventory.md", "owner_approval_ref": "owner-msg-1"}
    rec.update(kw)
    return rec


def test_a_complete_record_with_a_real_date_commit_and_report_is_accepted():
    assert S.validate_activation_record(_rec(), root=ROOT)["mode"] == "enforce"


@pytest.mark.parametrize("bad", [dict(activated_on="2026-13-45"), dict(activated_on="9999-12-31"), dict(activated_on="2026-02-30"), dict(commit="f" * 40), dict(verification_report="reports/none.md"),
                                 dict(verification_report="../x"), dict(verification_report="/etc/passwd"), dict(independent_verifier=" "), dict(independent_verifier="Gate-Stage-Implementer"),
                                 dict(independent_verifier=" gate-stage-implementer "), dict(independent_verifier="gate_stage.implementer"), dict(independent_verifier=None)])
def test_a_forged_record_is_refused(bad):
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(_rec(**bad), root=ROOT)


def test_activation_state_reads_only_a_valid_record_and_never_changes_the_mode(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config", dirs_exist_ok=True) if (ROOT / "config").exists() else (tmp_path / "config").mkdir()
    f = tmp_path / S.ACTIVATION_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(_rec()))
    assert S.activation_state(ROOT / "tracking" / ".." if False else tmp_path)["active"] is False      # the commit is not in this scratch directory: fails closed
    f.write_text("not json")
    assert S.activation_state(tmp_path)["active"] is False
    assert gate.current_mode({})["mode"] == "shadow"


# ------------------------------------------------------------------ operator key coverage (V2-L1..L4)
UI_SOURCE = (ROOT / "src" / "webapp" / "static" / "labauth.js").read_text()


def test_every_server_privileged_action_is_known_to_the_page():
    ui_name = lambda a: "ledger" if a.split(".")[1] == "prospective" and a.split(".")[0] in ("alpha", "ml") else a      # the page names the four prospective-ledger actions "ledger"
    missing = [a for a in LA.PRIVILEGED if f'"{ui_name(a)}"' not in UI_SOURCE]
    assert missing == [], f"labauth.js does not know: {missing}"


def test_the_four_scope_gap_actions_are_registered():
    assert {"ml.champion.commit", "ml.governance.approve", "ml.evaluation_plan.freeze", "ml.promote"} <= set(LA.PRIVILEGED)


# every call that writes a ledger, stage, approval or freeze store, and where it is allowed without an operator
STORE_WRITERS = {"pr.commit", "lc.commit_signal", "lc.settle_from_prices", "ch.commit_pair", "ch.look", "rc.freeze_plan", "gv.approve_deployment", "gv.halt", "gv.resume", "gv.rollback",
                 "gv.document_recovery", "gv.register_version", "fe.evaluate_plan", "registry.promote", "registry.delete_experiment", "trials.clear"}
EXEMPT = {
    "ch.look": "a recorded predeclared look at the evidence: it consumes no holdout and changes no stage; the typed actor is a documented limitation (KNOWN_LIMITATIONS)",
    "gv.halt": "a safety action: stopping must stay possible without a key; documented limitation",
    "gv.resume": "restores a halted state recorded in the same audit trail; documented limitation",
    "gv.rollback": "a safety action that restores a previous version; documented limitation",
    "gv.document_recovery": "a recording action with no stage or approval effect; documented limitation",
    "gv.register_version": "registers a version record; the approval that deploys it is privileged (ml.governance.approve)",
    "fe.evaluate_plan": "a job that consumes a plan that only a privileged freeze can create; documented limitation",
    "lc.commit_signal": "the signal route's own signed-token path (signalroute.py) or the privileged lab ledger commit",
    "lc.settle_from_prices": "the signal route's own path or the privileged settle_due",
    "pr.commit": "the privileged lab commit (alpha_kinds_b / ml_kinds_b) or a temporary demo registry",
}
WEBAPP = ROOT / "src" / "webapp"


def _calls(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        guarded = any("privileged" in ast.unparse(w.items[0].context_expr) for w in ast.walk(fn) if isinstance(w, ast.With) and w.items)
        guarded = guarded or "privileged_write" in ast.unparse(fn) or "ledger_write" in ast.unparse(fn) or "_authenticate" in ast.unparse(fn)
        for n in ast.walk(fn):
            if isinstance(n, ast.Call):
                name = ast.unparse(n.func).replace("self.", "")
                for w in STORE_WRITERS:
                    if name == w or name.endswith("." + w) and w.count(".") == 1:
                        yield path.name, fn.name, w, guarded


def test_every_function_that_writes_a_ledger_stage_approval_or_freeze_store_is_privileged_or_exempt_with_a_reason():
    unguarded = {(f, fn, w) for p in sorted(WEBAPP.glob("*.py")) for f, fn, w, g in _calls(p) if not g and w not in EXEMPT}
    assert unguarded == set(), unguarded
    assert all(isinstance(v, str) and len(v) > 20 for v in EXEMPT.values())
    found = {w for p in WEBAPP.glob("*.py") for _, _, w, _ in _calls(p)}
    assert {"ch.commit_pair", "rc.freeze_plan", "gv.approve_deployment", "registry.promote"} <= found


def test_privileged_actions_have_a_ui_text_and_a_class():
    for action, klass in LA.PRIVILEGED.items():
        assert klass in LA.CLASSES, action


def test_champion_commit_with_an_operator_key_is_recorded_under_the_operator_never_the_typed_actor(rt):
    running, app, env = rt
    h = Http(running)
    k = env["keys"]["alice"]
    base = {"champion": "g2c-c", "challenger": "g2c-d", "universe_version": "u1", "horizon": 1, "looks": [10, 20], "alpha": 0.05, "rule": "obrien_fleming", "assumptions": {"cost_bps": 7}, "data_cutoff": "2026-01-01", "actor": "mallory"}
    c, r = h.post("/api/ml/champion/register", base)
    assert c == 200, r
    pid = r["data"]["pair_id"] if "data" in r else r["pair_id"]
    assets = [f"A{i}" for i in range(8)]
    commit = {"pair": pid, "decision_ts": "2035-01-02", "forecasts": {"champion": {a: 0.01 for a in assets}, "challenger": {a: 0.02 for a in assets}}, "data_cutoff": "2026-01-01",
              "fit_cutoffs": {"champion": "2025-12-20", "challenger": "2025-12-28"}, "model_created": {"champion": "2025-12-21", "challenger": "2025-12-29"}, "actor": "mallory"}
    assert h.post("/api/ml/champion/commit", commit)[0] in (401, 403)
    c, r = h.post("/api/ml/champion/commit", commit, k)
    assert c == 200, r
    text = json.dumps(r)
    assert "mallory" not in text and "alice" in text
    assert k not in text
    ev = app.signalroute._audit_log().entries()
    assert any(e["event"] == "lab_privileged" and e["operator"] == "alice" and "ml.champion.commit" in json.dumps(e) for e in ev)
    assert k not in json.dumps(ev)


def test_evaluation_plan_freeze_without_a_key_is_refused_and_never_reaches_the_handler(rt):
    running, app, env = rt
    h = Http(running)
    c, _ = h.post("/api/ml/evaluation-plan/freeze", {"plan_id": "zz_not_a_plan"})
    assert c in (401, 403)


def test_the_registry_of_privileged_actions_is_exactly_this_set():
    assert set(LA.PRIVILEGED.values()) <= set(LA.CLASSES)
    assert set(LA.PRIVILEGED) == {"alpha.prospective.commit", "alpha.prospective.settle", "ml.prospective.commit", "ml.prospective.settle", "trials.reset", "ml.promote", "ml.delete",
                                  "ml.champion.commit", "ml.governance.approve", "ml.evaluation_plan.freeze"}


def test_every_registered_action_is_wired_in_the_source():
    src = "".join((WEBAPP / f).read_text() for f in ("alpha_kinds_b.py", "ml_kinds_b.py", "ml_api.py", "api.py", "ml_advanced_api.py"))
    for action in LA.PRIVILEGED:
        assert f'"{action}"' in src, action
    assert not re.search(r"actor=\"(alpha_lab_ui|ml_lab_ui)\"\)", (WEBAPP / "alpha_kinds_b.py").read_text() + (WEBAPP / "ml_kinds_b.py").read_text())
