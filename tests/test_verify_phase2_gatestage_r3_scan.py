"""INDEPENDENT verification (round 3) of the licence gate (src/dataplatform/gate.py, gate_stages.py): writer scan, activation validator, stage-3 classes, would-refuse decisions.
Not written by the implementer. Strict xfail pins fail under --runxfail for the stated reason; controls pass today. Synthetic only."""
from __future__ import annotations

import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.dataplatform import gate
from src.dataplatform import gate_stages as S
from src.dataplatform import registry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def found(text: str) -> bool:
    gate.ast_writes.cache_clear()
    return bool(gate._WRITER.search(text))


# ----------------------------------------------------------------------------------------------------------- writer scan: detected today (regression ledger)
DETECTED = {
    "exec_string": "exec(\"open('x','w').write('y')\")\n",
    "pathlib_write_text_var": "from pathlib import Path\np = Path('x')\np.write_text('y')\n",
    "pathlib_open_w": "from pathlib import Path\nwith Path('x').open('w') as f:\n    pass\n",
    "sqlite_insert": "import sqlite3\nc = sqlite3.connect('x.db')\nc.execute('insert into t values (1)')\n",
    "pd_to_parquet": "df.to_parquet('x')\n", "pd_to_csv": "df.to_csv('x.csv')\n", "pd_to_feather": "df.to_feather('x')\n", "pd_to_hdf": "df.to_hdf('x.h5','k')\n",
    "pd_to_pickle": "df.to_pickle('x.pkl')\n", "pd_to_excel": "df.to_excel('x.xlsx')\n", "pd_to_json": "df.to_json('x.json')\n", "pd_to_sql": "df.to_sql('t', con)\n",
    "np_savez": "import numpy as np\nnp.savez('x', a=a)\n", "np_save_alias": "import numpy as xp\nxp.save('x', a)\n", "pickle_dump": "import pickle\npickle.dump(o, f)\n",
    "zipfile_w": "import zipfile\nzipfile.ZipFile('x.zip','w')\n", "tarfile_open_w": "import tarfile\ntarfile.open('x.tar','w')\n",
    "requests_upload": "import requests\nrequests.post('http://h', files={'f': b'x'})\n",
    "urllib_upload": "import urllib.request\nurllib.request.urlopen(urllib.request.Request('http://h', data=b'x'))\n",
    "subprocess_shell_cp": "import subprocess\nsubprocess.run('cp a b', shell=True)\n", "os_system_cp": "import os\nos.system('cp a b')\n",
    "contextlib_open": "import contextlib\nwith contextlib.closing(open('x','w')) as f:\n    pass\n", "io_open_w": "import io\nio.open('x','w')\n", "codecs_open_w": "import codecs\ncodecs.open('x','w','utf8')\n",
    "os_open_flags": "import os\nos.open('x', os.O_WRONLY|os.O_CREAT)\n", "builtins_open": "import builtins\nbuiltins.open('x','w')\n", "from_builtins_alias": "from builtins import open as op\nop('x','wb')\n",
    "print_file_open": "print('x', file=open('o','w'))\n", "json_dump_alias": "from json import dump as d\nd(o, f)\n", "plt_savefig": "import matplotlib.pyplot as plt\nplt.savefig('x.png')\n",
    "joblib_dump": "import joblib\njoblib.dump(o,'x')\n", "torch_save": "import torch\ntorch.save(m,'x')\n", "smtplib_send": "import smtplib\nsmtplib.SMTP('h').sendmail(a,b,c)\n",
    "duckdb_sql_copy": "import duckdb\nduckdb.sql(\"COPY t TO 'x.csv'\")\n", "tempfile_ntf": "import tempfile\ntempfile.NamedTemporaryFile(delete=False)\n", "shutil_alias_from": "from shutil import copy\ncopy(a,b)\n",
    "os_alias_import": "import os as _o\n_o.rename(a,b)\n", "from_os_import_rename": "from os import rename\nrename(a,b)\n", "pathlib_touch": "from pathlib import Path\nPath('x').touch()\n",
    "pyarrow_write": "import pyarrow.parquet as pq\npq.write_table(t,'x')\n", "fsspec_open": "import fsspec\nfsspec.open('s3://b/x','wb')\n", "pd_excelwriter": "import pandas as pd\npd.ExcelWriter('x.xlsx')\n",
    "sys_stdout_redirect": "import sys\nsys.stdout = open('x','a')\n", "pandas_to_stata": "df.to_stata('x.dta')\n", "fig_write_html": "fig.write_html('x.html')\n",
}
# Missed today and already named in gate.RESIDUAL_BLIND_SPOTS (alias by assignment, getattr/eval, run-time command, unlisted third-party method, csv.writer): honest, not pinned
MISSED_DOCUMENTED = {
    "alias_open": "o = open\no('x','w')\n", "getattr_os_rename": "import os\ngetattr(os,'rename')(a,b)\n", "eval_string": "eval(\"__import__('os').rename('a','b')\")\n",
    "subprocess_var_cmd": "import subprocess\ncmd = ['cp','a','b']\nsubprocess.run(cmd)\n", "csv_writer_file": "import csv\nw = csv.writer(fh)\nw.writerow([1])\n",
    "model_save": "model.save('x')\n", "duckdb_copy_var": "import duckdb\nq = \"COPY t TO 'x.csv'\"\nduckdb.sql(q)\n",
}
CLEAN = {
    "read_open": "open('x').read()\n", "json_load": "import json\njson.load(f)\n", "pd_read": "import pandas as pd\npd.read_csv('x')\n", "stringio": "import io\nio.StringIO().write('x')\n",
    "str_replace": "s.replace('a','b')\n", "df_rename": "df.rename(columns={'a':'b'})\n", "requests_get": "import requests\nrequests.get('http://h')\n", "subproc_ls": "import subprocess\nsubprocess.run(['ls'])\n",
    "json_dumps": "import json\ns = json.dumps({})\n",
}


@pytest.mark.parametrize("name", sorted(DETECTED))
def test_planted_writer_idioms_are_detected(name):
    assert found(DETECTED[name]), name


@pytest.mark.parametrize("name", sorted(MISSED_DOCUMENTED))
def test_documented_residual_blind_spots_are_really_missed_so_the_list_is_not_a_fiction(name):
    assert not found(MISSED_DOCUMENTED[name]), name
    assert any(w in " ".join(gate.RESIDUAL_BLIND_SPOTS) for w in ("alias", "getattr", "built string", "run time", "unlisted", "csv.writer"))


@pytest.mark.parametrize("name", sorted(CLEAN))
def test_clean_controls_are_not_flagged(name):
    assert not found(CLEAN[name]), name


def _documented(*words) -> bool:
    return any(w.lower() in s.lower() for s in gate.RESIDUAL_BLIND_SPOTS for w in words)


@pytest.mark.xfail(strict=True, reason="V3-G-W1: a dynamic import (__import__('os').rename, importlib.import_module('shutil').copy) is neither detected nor named in RESIDUAL_BLIND_SPOTS (which lists only getattr/eval/exec)")
@pytest.mark.parametrize("snippet", ["__import__('os').rename(a,b)\n", "__import__('shutil').copy(a,b)\n", "import importlib\nimportlib.import_module('shutil').copy(a,b)\n"])
def test_dynamic_import_writers_are_detected_or_documented(snippet):
    assert found(snippet) or _documented("__import__", "importlib", "dynamic import")


@pytest.mark.xfail(strict=True, reason="V3-G-W2: a literal shell redirect (os.system('echo hi > x'), subprocess.run('...>x', shell=True)) is a writer with the target visible in the literal: neither detected nor documented")
@pytest.mark.parametrize("snippet", ["import os\nos.system('echo hi > x')\n", "import subprocess\nsubprocess.run('cat a >> b', shell=True)\n"])
def test_literal_shell_redirects_are_detected_or_documented(snippet):
    assert found(snippet) or _documented("redirect")


@pytest.mark.xfail(strict=True, reason="V3-G-W3: pandas.HDFStore('x.h5') (append mode by default) and numpy.memmap(..., mode='w+') write files and are neither detected nor documented")
@pytest.mark.parametrize("snippet", ["import pandas as pd\npd.HDFStore('x.h5')\n", "import numpy as np\nnp.memmap('x', mode='w+', shape=(2,))\n"])
def test_hdfstore_and_memmap_writers_are_detected_or_documented(snippet):
    assert found(snippet) or _documented("HDFStore", "memmap")


def test_scan_over_the_real_tree_every_experiment_and_benchmark_writer_is_in_the_scan_relative_paths():
    seen = {loc[5:] for loc in gate.scan(ROOT) if loc.startswith("file:")}
    tops = {p.relative_to(ROOT).as_posix() for d in ("experiments", "benchmarks") for p in (ROOT / d).rglob("*.py") if gate._WRITER.search(p.read_text(errors="ignore"))}
    assert len(tops) >= 20 and tops <= seen


@pytest.mark.xfail(strict=True, reason="V3-G-R1: scripts/run_ts_simulations.py (Wave 4, bce0556) is a writer with no inventory entry at tip 517d981, so the inventory is not total and tests/test_verify_phase2_gatestage_r2_scan.py::test_the_repository_scan_and_inventory_agree_today is red")
def test_real_tree_has_no_unmapped_writer_or_route_or_data_locator():
    """Control for the claim 'the inventory is total'. The merged Wave 4 script scripts/run_ts_simulations.py (bce0556) is a writer with no inventory entry: this test is RED at tip 517d981 for that reason (a real regression, not a pin)."""
    assert gate.unrouted() == [] and gate.stale() == []


# ----------------------------------------------------------------------------------------------------------- stage-3 class of ingest
@pytest.mark.xfail(strict=True, reason="V3-G-C1: writer.ingest is classed 'internal' (allowed unscoped: 'nothing leaves the working tree') but src/data/download.py, macro.py, crypto.py and altdata.py write into data/raw, which is git-TRACKED (218 files); only data/acquired is ignored and no module writes there")
def test_ingest_into_a_tracked_directory_is_not_classed_as_leaving_nothing_in_the_tree():
    ingest_targets_tracked = any(("data" in t and "raw" in t) for f in ("src/data/download.py", "src/data/macro.py", "src/data/crypto.py", "src/data/altdata.py") for t in [(ROOT / f).read_text()])
    tracked = subprocess.run(["git", "ls-files", "data/raw"], cwd=ROOT, capture_output=True, text=True).stdout.strip() != ""
    assert ingest_targets_tracked and tracked
    d = S.staged_decision("writer.ingest")
    assert d.would_refuse or not d.internal_unscoped


# ----------------------------------------------------------------------------------------------------------- the would-refuse list: eight paths by reasoning from the rights registry
EXPECT = {
    "data.committed_etf_csv": True,            # yahoo/equity_etf_daily redistribution 'no'
    "data.committed_factors": True,            # fama_french redistribution unknown (unverified) -> denied
    "data.committed_framework": True,          # fred redistribution unknown (verified terms, still unknown) -> denied
    "data.committed_fomc_text": True,          # no registry row -> fail closed
    "route.fund_pit_export": True,             # raw_data_export, datasets not declared -> denied
    "route.health_report": False,              # internal display, local
    "writer.state": False,                     # internal retention
    "client.vendor_echarts": False,            # vendored third-party code
}


@pytest.mark.parametrize("path_id,refuse", sorted(EXPECT.items()))
def test_would_refuse_decision_matches_reasoning_from_the_rights_registry(path_id, refuse):
    assert S.staged_decision(path_id).would_refuse is refuse


def test_no_dataset_with_an_unknown_or_no_redistribution_right_is_permitted_for_any_export_class_operation():
    rows = [r for r in registry.rows() if not r.licence.permits("redistribution")]
    assert len(rows) >= 20
    for r in rows:
        for op in ("raw_data_export", "redistribution", "repository_bundling", "publication"):
            with pytest.raises(registry.LicenceError):
                registry.owner_gate(op, r.provider, r.dataset)


def test_declared_scope_cannot_be_narrowed_and_unknown_scope_is_denied_for_every_export_path():
    for p in gate.PATHS:
        if S.GATE_CLASS[p.id] == "export":
            assert S.staged_decision(p.id).would_refuse is True, p.id                               # none of the 26 export paths is allowed without a verified scope
            assert S.staged_decision(p.id, ("nonexistent/ds",)).would_refuse is True, p.id            # an unregistered dataset is denied too
    assert sum(S.staged_decision(p.id).would_refuse for p in gate.PATHS) == 26


def test_no_override_parameter_exists_anywhere_and_the_amendment_text_and_code_agree():
    for fn in (S.staged_decision, gate.check_path, gate.guard, S.validate_activation_record, registry.licence_gate, registry.owner_gate):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"override", "force", "reason", "bypass", "allow", "approved"}, (fn.__name__, params)
    text = (ROOT / "docs" / "phase_ii" / "amendments.md").read_text()
    assert "no operator or configuration override can turn a missing right into a granted one" in text
    assert gate.current_mode({})["mode"] == "shadow"
    with pytest.raises(gate.GateError):
        gate.current_mode({gate.MODE_ENV: "override"})


def test_shadow_is_the_default_and_no_activation_file_is_committed():
    assert gate.current_mode({})["mode"] == "shadow"
    assert not (ROOT / S.ACTIVATION_FILE).exists()
    assert S.activation_state()["active"] is False


# ----------------------------------------------------------------------------------------------------------- activation validator forgery
def _head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def rec(**kw):
    r = {"activated_on": "2026-12-25", "commit": _head(), "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": "stage-4-verifier",
         "verification_report": "docs/data_raw_inventory.md", "owner_approval_ref": "owner-msg-1"}
    r.update(kw)
    return r


def test_negative_control_a_valid_record_is_accepted():
    assert S.validate_activation_record(rec(), root=ROOT, today=__import__("datetime").date(2026, 12, 25))["mode"] == "enforce"


@pytest.mark.parametrize("bad", [dict(activated_on="9999-12-31"), dict(activated_on="2026-02-30"), dict(activated_on="2026-12-25\n"), dict(activated_on="\u0662\u0660\u0662\u0666-\u0661\u0662-\u0662\u0665"),
                                 dict(activated_on="2026-12-26"), dict(commit="0" * 40), dict(commit=_head()[:12]), dict(commit=_head().upper()), dict(verification_report="../README.md"),
                                 dict(verification_report="/etc/passwd"), dict(verification_report="docs"), dict(verification_report="docs\\..\\README.md"), dict(verification_report="nope.md"),
                                 dict(independent_verifier="Gate Stage Implementer"), dict(independent_verifier="GATE-STAGE-IMPLEMENTER"), dict(independent_verifier="gate\u200b-stage-implementer"),
                                 dict(independent_verifier=""), dict(mode="Enforce"), dict(mapping_digest="0" * 64), dict(foo=1)])
def test_forged_records_are_refused(bad):
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec(**bad), root=ROOT, today=__import__("datetime").date(2026, 12, 25))


@pytest.mark.xfail(strict=True, reason="V3-A1: the implementer comparison strips non-ASCII instead of normalising it: fullwidth and ligature spellings of the implementer's own identity pass as 'independent' (NFKC fold missing)")
@pytest.mark.parametrize("v", ["\uff47\uff41\uff54\uff45-stage-implementer", "\uff27ate-stage-implementer", "\U0001d420ate-stage-implementer"])
def test_unicode_variants_of_the_implementer_are_not_independent(v):
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec(independent_verifier=v), root=ROOT)


@pytest.mark.xfail(strict=True, reason="V3-A2: a symlink inside the repository that points outside it is accepted as the verification report (is_file() follows the link; the path is never resolved against the root)")
def test_a_symlinked_report_that_escapes_the_repository_is_refused():
    link = ROOT / "docs" / "zz_r3_link.md"
    link.symlink_to("/etc/hostname")
    try:
        with pytest.raises(S.GateStageError):
            S.validate_activation_record(rec(verification_report="docs/zz_r3_link.md"), root=ROOT)
    finally:
        link.unlink()


@pytest.mark.xfail(strict=True, reason="V3-A3: any existing repository file is accepted as the stage-4 verification report (README.md validates): the report is not required to name the mapping digest it verified")
def test_the_report_must_bind_the_mapping_digest_it_verified():
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec(verification_report="README.md"), root=ROOT)


@pytest.mark.xfail(strict=True, reason="V3-A4: owner_approval_ref is only checked for truthiness: a single space (or any string) is an accepted owner approval reference")
def test_a_blank_owner_approval_reference_is_refused():
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec(owner_approval_ref="   "), root=ROOT)


@pytest.mark.xfail(strict=True, reason="V3-A5: the commit only has to EXIST in the object store: a commit that is not an ancestor of HEAD (another branch's tip) is accepted as the commit at which enforcement became the default")
def test_the_activation_commit_must_be_an_ancestor_of_head():
    out = subprocess.run("git for-each-ref --format='%(objectname)' refs/heads", shell=True, cwd=ROOT, capture_output=True, text=True).stdout.split()
    other = next((c for c in out if subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=ROOT).returncode != 0), None)
    if other is None:
        pytest.skip("every local branch tip is an ancestor of HEAD")
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec(commit=other), root=ROOT)


def test_activation_state_reports_inactive_for_a_forged_file_and_never_changes_the_mode(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / S.ACTIVATION_FILE).write_text('{"activated_on": "2999-01-01"}')
    assert S.activation_state(tmp_path)["active"] is False
    assert gate.current_mode({})["mode"] == "shadow"
    assert os.environ.get(gate.MODE_ENV) in (None, "", "shadow")


# ----------------------------------------------------------------------------------------------------------- controls that replace assertions the fixer dropped when retiring older tests
def test_inventory_recall_and_doc_parenthetical_controls_dropped_by_the_retirements():
    import json
    inv = json.loads((ROOT / "reports" / "data_raw_inventory.json").read_text())
    ent = {e["path"]: e for e in inv["entries"]}
    assert "src/assistant/documents.py" in ent["data/raw/text/fomc/manifest.json"]["research_dependencies"]["direct_references"]
    assert not any(r.startswith("tests/") for e in inv["entries"] for r in e["research_dependencies"]["direct_references"] + e["research_dependencies"]["group_loader_references"])
    md = (ROOT / "docs" / "data_raw_inventory.md").read_text()
    assert "provider files with no comparable manifest hash: 2 (data/raw/altdata/cftc_positioning.csv, data/raw/text/fomc/manifest.json)" in md
    assert inv["n_files"] == 228 and inv["hash_mismatches"] == [] or inv["hash_mismatches"] == 0


def test_activation_state_is_active_for_a_complete_record_in_a_real_scratch_repository_and_still_never_changes_the_mode(tmp_path):
    """The retired test asserted that a well-formed record is accepted by activation_state; its replacement only asserted the inactive case. This control restores the positive case (scratch git repo, today's date)."""
    import json
    from datetime import datetime, timezone
    run = lambda *a: subprocess.run(a, cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()
    run("git", "init", "-q")
    (tmp_path / "report.md").write_text(f"verification of {S.mapping_digest()}\n")
    (tmp_path / "config").mkdir()
    run("git", "add", "-A")
    run("git", "-c", "user.email=a@b.c", "-c", "user.name=v", "commit", "-qm", "x")
    record = {"activated_on": datetime.now(timezone.utc).date().isoformat(), "commit": run("git", "rev-parse", "HEAD"), "mode": "enforce", "mapping_digest": S.mapping_digest(),
              "independent_verifier": "stage-4-verifier", "verification_report": "report.md", "owner_approval_ref": "owner-msg-1"}
    (tmp_path / S.ACTIVATION_FILE).write_text(json.dumps(record))
    assert S.activation_state(tmp_path)["active"] is True
    assert gate.current_mode({})["mode"] == "shadow"                       # reporting an active record does not switch the gate: activation is a separate lead action
    record["mapping_digest"] = "0" * 64
    (tmp_path / S.ACTIVATION_FILE).write_text(json.dumps(record))
    assert S.activation_state(tmp_path)["active"] is False
