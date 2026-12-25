"""Gate-stage round 3 (V3-*): corrected tests that replace the retired older ones and keep the controls that the verifier restored. Written by the IMPLEMENTER: NOT an independent verification."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from src.dataplatform import gate
from src.dataplatform import gate_stages as S
from tests.test_signedtoken_route import E, commit_body, env, flow, live, register, rt  # noqa: F401  (fixtures)
from tests.test_verify_signedtoken_http import committed, raw_request

ROOT = Path(__file__).resolve().parents[1]


def test_duplicate_json_keys_are_rejected_not_resolved_by_last_value_wins(rt):
    """Faithful replacement of the retired smuggling test: the claim is that a duplicated parameter cannot carry a different value than the one the token authorised; the route now rejects the body outright."""
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=107)
    d, tok = flow(http, commit_body(pid, name="dup3", horizon=5), k)
    for first, second in ((3, 5), (5, 3)):
        raw = ('{"operation":"ledger.commit_panel","token":"%s","params":{"panel_id":"%s","name":"dup3","version":"1","horizon":%d,"horizon":%d}}' % (tok, pid, first, second)).encode()
        c, _, data = raw_request(http.r, "POST", E, raw, {"Authorization": "Bearer " + k})
        assert c == 400, (first, second, c, data)
    assert committed(app, "dup3") == []                                                    # the token was never spent on a duplicate-key body
    c, _, data = raw_request(http.r, "POST", E, ('{"operation":"ledger.commit_panel","token":"%s","params":{"panel_id":"%s","name":"dup3","version":"1","horizon":5}}' % (tok, pid)).encode(), {"Authorization": "Bearer " + k})
    assert c == 200 and json.loads(data)["result"]["committed"], data                     # the same token still works for the unambiguous body


def test_the_inventory_is_total_at_the_tip_including_the_wave4_writers():
    assert gate.unrouted() == [] and gate.stale() == []
    seen = gate.inventory_locators()
    assert {"file:scripts/run_ts_simulations.py", "file:scripts/run_ts_retrospective.py"} <= seen


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. round 5 refuses every non-ASCII verifier name (V5-A1) instead of folding it; ASCII spellings still fold: see test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_unicode_folding_of_the_implementer_identity():
    for v in ("\uff47\uff41\uff54\uff45-stage-implementer", "\uff27ate-stage-implementer", "\U0001d420ate-stage-implementer", "gate\u200b-stage-implementer", "GATE stage Implementer", "ga\u0301te-stage-implementer"):
        assert S._norm_identity(v) == S._norm_identity("gate-stage-implementer"), v
    assert S._norm_identity("stage-4-verifier") != S._norm_identity("gate-stage-implementer")
    assert S._norm_identity("\u200b \u2060") == ""


@pytest.mark.parametrize("snippet,expected", [
    ("__import__('os').rename(a, b)\n", True), ("__import__('os').getcwd()\n", False),
    ("import importlib\nimportlib.import_module('shutil').copy(a, b)\n", True), ("import importlib\nimportlib.import_module(name).copy(a, b)\n", False),   # a non-literal name is a documented blind spot
    ("import os\nos.system('echo hi > x')\n", True), ("import os\nos.system('ls 2>/dev/null')\n", False), ("import os\nos.system('ls 2>&1')\n", False), ("import os\nos.system('ls -l')\n", False),
    ("import pandas as pd\npd.HDFStore('x.h5')\n", True), ("import numpy as np\nnp.memmap('x', mode='w+', shape=(2,))\n", True), ("import numpy as np\nnp.memmap('x', mode='r', shape=(2,))\n", False),
])
def test_round3_scan_idioms_and_their_clean_controls(snippet, expected):
    gate.ast_writes.cache_clear()
    assert gate.ast_writes(snippet) is expected


def test_the_blind_spot_list_names_the_non_literal_cases():
    text = " ".join(gate.RESIDUAL_BLIND_SPOTS).lower()
    assert "non-literal" in text or "not a literal" in text
    assert "redirect" in text and "memmap" in text


# ------------------------------------------------------------------ per-script records
# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. round 4 gives every scripts/*.py a record (68 records, not 25); corrected in test_verify_phase2_gatestage4.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_every_experiment_benchmark_and_wave4_script_in_the_scripts_path_has_a_record_and_the_records_match_the_code():
    from src.dataplatform import gate_scripts as GS
    loc = {l[5:] for p in gate.PATHS if p.id == "writer.scripts" for l in p.locators if l.startswith("file:")}
    wanted = {f for f in loc if f.startswith(("experiments/", "benchmarks/"))} | {"scripts/run_ts_simulations.py", "scripts/run_ts_retrospective.py"}
    assert wanted == set(GS.SCRIPTS) and len(wanted) == 25
    for f, r in GS.SCRIPTS.items():
        text = (ROOT / f).read_text(encoding="utf-8")
        downloads = any(m in text for m in ("YahooDownloader(", "ensure_macro_raw", "ensure_alt_raw", "ensure_crypto_raw", "urlopen", "requests.get", "from_pretrained", "fetch_curve", "download_universe"))
        if r["downloads"]:
            assert r["acquisition"] != "none", f
        else:
            assert not downloads, f"{f} downloads but its record says it does not"
        assert r["independently_verified"] is False and r["implementer_reviewed"] is True, f
    assert GS.summary()["independently_verified"] == 0


def test_no_downloader_in_the_experiments_points_at_the_tracked_raw_directory():
    text = (ROOT / "experiments" / "stage01_data.py").read_text()
    assert "YahooDownloader(\n        acquisition_dir(cfg.root)" in text
    assert 'cfg.path("raw")' not in text


def test_plant_bugs_refuses_a_real_checkout_and_a_record_inside_a_tracked_tree(tmp_path):
    from experiments import plant_bugs as pb
    with pytest.raises(SystemExit):
        pb.audit(ROOT, "src/x.py", ["tests/x.py"], [], 5)
    scratch = tmp_path / "w"
    (scratch / ".git").mkdir(parents=True)
    with pytest.raises(SystemExit):
        pb.audit(scratch, "src/x.py", ["tests/x.py"], [], 5)
    for out in (ROOT / "src" / "x.json", ROOT / "tests" / "x.json", ROOT / "docs" / "x.json"):
        with pytest.raises(SystemExit):
            pb.refuse_tracked_out(out)
    pb.refuse_tracked_out(tmp_path / "ok.json")


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. the inventory now lists 87 script records (every scripts/*.py), not 25; see test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_the_gate_scripts_and_stages_report_lists_the_script_records():
    inv = json.loads((ROOT / "reports" / "data_raw_inventory.json").read_text())
    assert len(inv["script_mappings"]) == 25 and all(v["independently_verified"] is False for v in inv["script_mappings"].values())


def test_internal_workflows_with_unknown_scope_are_not_blocked_and_say_so_without_ingest():
    for pid in ("writer.state", "writer.append_logs", "writer.experiment_cache", "route.health_snapshots", "route.health_report", "writer.model_serialisation"):
        d = S.staged_decision(pid)
        assert S.GATE_CLASS[pid] == "internal" and not d.would_refuse and d.internal_unscoped and "awaiting independent verification" in d.note, pid


# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. round 4 wires staged_decision into the gate (gate.guard under a validated activation record); corrected in test_verify_phase2_gatestage4.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_acquisition_is_not_refused_without_a_declared_scope_but_is_not_called_internal_and_nothing_in_the_product_calls_the_decision():
    d = S.staged_decision("writer.ingest")
    assert not d.internal_unscoped and not d.would_refuse and not any("acquisition" in str(x) for x in d.refusals)
    callers = [p for p in (ROOT / "src").rglob("*.py") if "staged_decision" in p.read_text(errors="ignore") and p.name != "gate_stages.py"]
    assert callers == []
    assert S.staged_decision("writer.ingest", ("sec_edgar/companyfacts",)).would_refuse                         # a declared dataset with unknown retention is still denied
