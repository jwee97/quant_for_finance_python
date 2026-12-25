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
    shutil.copytree(ROOT / ".github" / "workflows", root / ".github" / "workflows")                    # round 4: the CI workflows that publish files are inventoried, so the scratch tree needs them
    shutil.copytree(ROOT / "docs" / "notebooks", root / "docs" / "notebooks", ignore=ign) if (ROOT / "docs" / "notebooks").is_dir() else None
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


# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. the round-4 validator refuses docs/data_raw_inventory.md as a report (the implementer's own script generates it, V4-A3).
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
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


# every call that writes a ledger, stage, approval, freeze or evaluation store, and where it is allowed without an operator
STORE_WRITERS = {"pr.commit", "lc.commit_signal", "lc.settle_from_prices", "ch.commit_pair", "ch.look", "rc.freeze_plan", "rc.void_plan", "rc.reserve", "rc.begin_evaluation", "gv.approve_deployment", "gv.halt",
                 "gv.resume", "gv.rollback", "gv.document_recovery", "gv.register_version", "fe.evaluate_plan", "registry.promote", "registry.delete_experiment", "trials.clear"}
MODULE_ALIAS = {"research_controls": "rc", "governance": "gv", "champion": "ch", "prospective": "pr", "lifecycle": "lc", "frozen_eval": "fe"}      # the conventional name each store module is imported as
EXEMPT = {
    "ch.look": "since round 3 guarded by the operator key (ml.champion.look); kept in the list so that an unguarded regression stays named. A look spends a predeclared look and records a verdict that PROMOTES NOTHING (ch.look never calls a promoting function: tested)",
    "gv.halt": "a safety action: stopping must stay possible without a key (open by design); the typed actor is a documented limitation",
    "gv.resume": "since round 3 guarded by the operator key (ml.governance.resume); kept in the list so that an unguarded regression stays named",
    "gv.rollback": "since round 3 guarded by the operator key (ml.governance.rollback); kept in the list so that an unguarded regression stays named",
    "gv.document_recovery": "a recording action with no stage or approval effect; documented limitation",
    "gv.register_version": "registers a version record; the approval that deploys it is privileged (ml.governance.approve)",
    "fe.evaluate_plan": "since round 3 reached only through the privileged ml.evaluate job submission; kept in the list so that an unguarded regression stays named",
    "lc.commit_signal": "the signal route's own signed-token path (signalroute.py) or the privileged lab ledger commit",
    "lc.settle_from_prices": "the signal route's own path or the privileged settle_due",
    "pr.commit": "the privileged lab commit (alpha_kinds_b / ml_kinds_b) or a temporary demo registry",
}
EXEMPT_CALLS = {("ml_api.py", "promote", "registry.promote"): "the else-branch only: stage none or archived takes a model OUT of use and needs nothing; staging and production are inside ml.promote (decided from persisted evidence, never from the request)"}
WEBAPP = ROOT / "src" / "webapp"


def _module_aliases(tree) -> dict:
    """Module aliases (``research_controls as RC`` -> ``rc``) and from-imported functions (``from ..ml.research_controls import freeze_plan`` -> ``freeze_plan`` = ``rc.freeze_plan``)."""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            base = (n.module or "").rsplit(".", 1)[-1]
            for a in n.names:
                if a.name in MODULE_ALIAS:
                    out[a.asname or a.name] = MODULE_ALIAS[a.name]
                elif base in MODULE_ALIAS:
                    out[a.asname or a.name] = MODULE_ALIAS[base] + "." + a.name               # a bare function imported from a store module
        elif isinstance(n, ast.Import):
            for a in n.names:
                base = a.name.rsplit(".", 1)[-1]
                if base in MODULE_ALIAS:
                    out[a.asname or base] = MODULE_ALIAS[base]
    return out


def _calls(path: Path):
    """(file, function, canonical store-writer, guarded). A store writer is found as a CALL or as a REFERENCE (an attribute alias ``self.w = self.registry.promote``, a dict of callables, ``functools.partial(self.registry.promote, ...)``),
    through ``getattr(obj, 'name')`` with a literal name, through local aliases (``reg = self.registry``), module aliases (``research_controls as RC``) and bare from-imports. Guarded only when the node sits inside a
    ``with ...privileged(...)`` block (or the function uses the signal route's own authenticated write)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mod_alias = _module_aliases(tree)
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        local = {}
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], (ast.Name, ast.Attribute)):
                local[ast.unparse(n.targets[0]).replace("self.", "")] = ast.unparse(n.value).replace("self.", "")
        whole = ast.unparse(fn)
        fn_guarded = "privileged_write" in whole or "ledger_write" in whole or "_authenticate" in whole
        spans = [(w.lineno, w.end_lineno) for w in ast.walk(fn) if isinstance(w, ast.With) and any("privileged" in ast.unparse(i.context_expr) for i in w.items)]

        def resolve(text: str) -> str:
            text = text.replace("self.", "")
            head, _, rest = text.partition(".")
            if head in mod_alias:
                return mod_alias[head] + ("." + rest if rest else "")
            if text in local:
                return local[text]
            if head in local and rest:
                return local[head] + "." + rest
            return text

        def match(name: str):
            for w in STORE_WRITERS:
                if name == w or name.endswith("." + w) and w.count(".") == 1:
                    return w
            return None

        for n in ast.walk(fn):
            name = None
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr" and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                name = resolve(ast.unparse(n.args[0])) + "." + n.args[1].value                  # getattr(self.registry, 'promote')
            elif isinstance(n, ast.Attribute):
                name = resolve(ast.unparse(n))
            elif isinstance(n, ast.Name) and n.id in mod_alias and "." in mod_alias[n.id] and isinstance(getattr(n, "ctx", None), ast.Load):
                name = mod_alias[n.id]                                                          # a bare imported store function
            w = match(name) if name else None
            if w:
                yield path.name, fn.name, w, fn_guarded or any(a <= n.lineno <= b for a, b in spans)


def test_every_function_that_writes_a_ledger_stage_approval_or_freeze_store_is_privileged_or_exempt_with_a_reason():
    unguarded = {(f, fn, w) for p in sorted(WEBAPP.glob("*.py")) for f, fn, w, g in _calls(p) if not g and w not in EXEMPT and (f, fn, w) not in EXEMPT_CALLS}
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
                                  "ml.champion.commit", "ml.governance.approve", "ml.evaluation_plan.freeze", "ml.champion.look", "ml.governance.rollback", "ml.governance.resume", "ml.evaluate"}


def test_every_registered_action_is_wired_in_the_source():
    src = "".join((WEBAPP / f).read_text() for f in ("alpha_kinds_b.py", "ml_kinds_b.py", "ml_api.py", "api.py", "ml_advanced_api.py"))
    for action in LA.PRIVILEGED:
        assert f'"{action}"' in src, action
    assert not re.search(r"actor=\"(alpha_lab_ui|ml_lab_ui)\"\)", (WEBAPP / "alpha_kinds_b.py").read_text() + (WEBAPP / "ml_kinds_b.py").read_text())


def test_champion_look_cannot_promote_and_needs_the_key():
    import inspect
    from src.ml import champion as ch
    src = inspect.getsource(ch.look)
    assert '"promotes": False' in src and "promote(" not in src and "approve_deployment" not in src and "set_stage" not in src
    assert "ml.champion.look" in LA.PRIVILEGED


def test_the_guard_resolves_aliases_and_sees_void_plan_and_unguarded_calls_next_to_a_guarded_one(tmp_path):
    plant = tmp_path / "zz_plant_api.py"
    plant.write_text("from ..ml import research_controls as RC\nclass Api:\n    def a(self, b):\n        reg = self.registry\n        reg.promote(b['m'], 'production', actor='x')\n"
                     "    def b(self, b):\n        RC.void_plan(self.registry, b['p'], 'r', 'x')\n"
                     "    def c(self, b):\n        with LA.privileged(self.app, 'x', []):\n            self.registry.promote(1)\n        self.registry.delete_experiment(2)\n")
    got = {(fn, w, g) for _, fn, w, g in _calls(plant)}
    assert got == {("a", "registry.promote", False), ("b", "rc.void_plan", False), ("c", "registry.promote", True), ("c", "registry.delete_experiment", False)}


# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. the round-4 validator requires a git-tracked report with a 'Verifier:' line naming the recorded verifier (V4-A4..A6); corrected in test_verify_phase2_gatestage4.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_a_commit_that_is_not_an_ancestor_of_head_is_refused_in_a_scratch_repository(tmp_path):
    """V3-A5 proven here, because the independent pin skips when every local branch is an ancestor of HEAD."""
    run = lambda *a: subprocess.run(a, cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()
    run("git", "init", "-q", "-b", "main")
    (tmp_path / "report.md").write_text(f"verification of {S.mapping_digest()}\n")
    run("git", "add", "-A")
    run("git", "-c", "user.email=a@b.c", "-c", "user.name=v", "commit", "-qm", "base")
    run("git", "checkout", "-q", "-b", "other")
    (tmp_path / "x.txt").write_text("x")
    run("git", "add", "-A")
    run("git", "-c", "user.email=a@b.c", "-c", "user.name=v", "commit", "-qm", "other")
    other = run("git", "rev-parse", "HEAD")
    run("git", "checkout", "-q", "main")
    base = run("git", "rev-parse", "HEAD")
    rec = {"activated_on": "2026-12-25", "commit": base, "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": "stage-4-verifier", "verification_report": "report.md", "owner_approval_ref": "owner-msg-1"}
    assert S.validate_activation_record(rec, root=tmp_path)["commit"] == base
    with pytest.raises(S.GateStageError, match="ancestor"):
        S.validate_activation_record({**rec, "commit": other}, root=tmp_path)


# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. same: the report must carry the Verifier line (V4-A4); corrected in test_verify_phase2_gatestage4.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_a_report_that_does_not_cite_the_digest_and_a_symlinked_directory_are_refused(tmp_path):
    run = lambda *a: subprocess.run(a, cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()
    run("git", "init", "-q", "-b", "main")
    (tmp_path / "report.md").write_text("no digest here\n")
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "r.md").write_text(f"{S.mapping_digest()}\n")
    (tmp_path / "linkdir").symlink_to(tmp_path / "real")
    run("git", "add", "-A")
    run("git", "-c", "user.email=a@b.c", "-c", "user.name=v", "commit", "-qm", "base")
    rec = {"activated_on": "2026-12-25", "commit": run("git", "rev-parse", "HEAD"), "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": "stage-4-verifier", "verification_report": "report.md", "owner_approval_ref": "owner-msg-1"}
    with pytest.raises(S.GateStageError, match="digest"):
        S.validate_activation_record(rec, root=tmp_path)
    with pytest.raises(S.GateStageError, match="symlink"):
        S.validate_activation_record({**rec, "verification_report": "linkdir/r.md"}, root=tmp_path)
    assert S.validate_activation_record({**rec, "verification_report": "real/r.md"}, root=tmp_path)["mode"] == "enforce"


def test_acquisition_helper_routes_new_downloads_to_the_ignored_directory_and_never_to_the_tracked_one(tmp_path):
    from src.data.acquisition import acquisition_dir, committed_dir, working_dir
    (committed_dir(tmp_path, "macro")).mkdir(parents=True)
    for n in ("A.csv", "B.csv"):
        (committed_dir(tmp_path, "macro") / n).write_text("x")
    assert working_dir(tmp_path, "macro", ["A.csv", "B.csv"]) == committed_dir(tmp_path, "macro")                 # complete committed set: read in place, nothing acquired
    assert working_dir(tmp_path, "macro", ["A.csv", "B.csv"], refresh=True) == acquisition_dir(tmp_path, "macro")   # a forced refresh never writes into the tracked directory
    assert working_dir(tmp_path, "macro", ["A.csv", "C.csv"]) == acquisition_dir(tmp_path, "macro")                # a missing file is downloaded into the ignored directory
    assert "data/acquired/" in (ROOT / ".gitignore").read_text()
    assert acquisition_dir(tmp_path).relative_to(tmp_path).as_posix() == "data/acquired"


def test_the_ingest_class_is_not_nothing_leaves_the_tree_and_no_downloader_writes_into_data_raw_directly():
    d = S.staged_decision("writer.ingest")
    assert S.GATE_CLASS["writer.ingest"] == "ingest" and not d.internal_unscoped and not d.would_refuse and "data/acquired" in d.note
    for f in ("macro.py", "altdata.py", "crypto.py"):
        text = (ROOT / "src" / "data" / f).read_text()
        assert 'config.root / "data" / "raw"' not in text, f
        assert "working_dir(" in text, f
