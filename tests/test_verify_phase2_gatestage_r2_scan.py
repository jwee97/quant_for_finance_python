"""INDEPENDENT verification (round 2) of the staged licence gate (src/dataplatform/gate.py scan, gate_stages.py). Fresh planted writers and clean controls; the operation mapping re-derived; override and activation-record attacks.
Not written by the implementer. Strict xfail pins fail under --runxfail for the stated reason."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as gs, registry

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------------------------------------------- planted writers that the scan MUST find (controls: pass today)
DETECTED = {
    "os_rename": "import os\nos.rename(a,b)\n", "os_replace": "import os\nos.replace(a,b)\n", "open_wb": "f=open(p,'wb')\n", "open_append_kw": "f=open(p,mode='a')\n", "path_write_text": "from pathlib import Path\nPath(p).write_text('x')\n",
    "path_write_bytes": "from pathlib import Path\nPath(p).write_bytes(b'x')\n", "to_parquet": "df.to_parquet(p)\n", "to_csv": "df.to_csv(p)\n", "to_json": "df.to_json(p)\n", "pq_write_table": "import pyarrow.parquet as pq\npq.write_table(t,p)\n",
    "sqlite": "import sqlite3\nsqlite3.connect('x')\n", "json_dump": "import json\njson.dump(o,f)\n", "zipfile": "import zipfile\nzipfile.ZipFile(p,'w')\n", "tarfile": "import tarfile\ntarfile.open(p,'w:gz')\n",
    "gzip": "import gzip\ngzip.open(p,'wb')\n", "urlretrieve": "import urllib.request\nurllib.request.urlretrieve(u,p)\n", "os_open": "import os\nos.open(p, os.O_WRONLY|os.O_CREAT)\n", "io_open": "import io\nio.open(p,'w')\n",
    "np_savez": "import numpy as np\nnp.savez(p,a=a)\n", "np_alias": "import numpy as xp\nxp.save(p,a)\n", "joblib": "import joblib\njoblib.dump(o,p)\n", "savefig": "import matplotlib.pyplot as plt\nplt.savefig(p)\n",
    "path_open_ctx": "from pathlib import Path\nwith Path(p).open('w') as f: pass\n", "path_open_kw": "from pathlib import Path\nPath(p).open(mode='w')\n", "print_file": "print('x', file=open(p,'a'))\n",
    "shutil_copytree": "import shutil\nshutil.copytree(a,b)\n", "shutil_copyfile": "import shutil\nshutil.copyfile(a,b)\n", "shutil_move": "import shutil\nshutil.move(a,b)\n", "to_sql": "df.to_sql('t',con)\n",
    "to_excel": "df.to_excel(p)\n", "pickle": "import pickle\npickle.dump(o,f)\n", "ifexp_mode": "f=open(p,'w' if x else 'a')\n", "open_plus": "f=open(p,'r+')\n",
}
CLEAN = {
    "read_csv": "import pandas as pd\ndf=pd.read_csv(p)\nopen(p,'r').read()\nopen(p)\n", "listdir": "import os\nos.path.exists(p)\nx=os.listdir(p)\n", "read_bin": "with open(p,'rb') as f: d=f.read()\n",
    "stringio": "import io\ns=io.StringIO()\ns.write('x')\n", "pandas_rename": "df=df.rename(columns={'a':'b'})\ns=s.replace('a','b')\n", "json_loads": "import json\njson.loads(s)\n",
}
# ---------------------------------------------------------------------------------------------------------------- writers the scan MISSES (pins)
MISSED = {
    "W1_polars_duckdb_arrow": {"polars_csv": "df.write_csv(p)\n", "polars_parquet": "df.write_parquet(p)\n", "polars_sink": "lf.sink_parquet(p)\n", "polars_ipc": "df.write_ipc(p)\n", "polars_ndjson": "df.write_ndjson(p)\n",
                               "duckdb_copy": "import duckdb\ncon=duckdb.connect()\ncon.execute(\"COPY t TO 'out.csv'\")\n", "duckdb_export": "con.execute(\"EXPORT DATABASE 'd'\")\n", "duckdb_file": "import duckdb\ncon=duckdb.connect('x.db')\n",
                               "arrow_dataset": "import pyarrow.parquet as pq\npq.write_to_dataset(t, root)\n", "arrow_csv": "import pyarrow.csv as pc\npc.write_csv(t,p)\n", "arrow_ipc": "import pyarrow as pa\nw=pa.ipc.new_file(p, s)\n"},
    "W2_aliased_movers_and_path_methods": {"from_shutil_copyfile": "from shutil import copyfile\ncopyfile(a,b)\n", "shutil_alias": "import shutil as sh\nsh.copy(a,b)\n", "from_shutil_move": "from shutil import move\nmove(a,b)\n",
                                           "path_rename": "from pathlib import Path\nPath(a).rename(b)\n", "path_replace": "from pathlib import Path\nPath(a).replace(b)\n", "path_touch": "from pathlib import Path\nPath(p).touch()\n",
                                           "os_symlink": "import os\nos.symlink(a,b)\n", "os_link": "import os\nos.link(a,b)\n", "json_from_dump": "from json import dump\ndump(o,f)\n"},
    "W3_mode_in_a_variable": {"mode_var": "m='w'\nf=open(p,m)\n", "mode_fstring": "f=open(p,mode=f'w')\n", "mode_param": "def w(p, mode='w'):\n    return open(p, mode)\n"},
    "W4_logging_file_handlers": {"filehandler": "import logging\nlogging.FileHandler(p)\n", "rotating": "from logging.handlers import RotatingFileHandler\nRotatingFileHandler(p)\n", "shelve": "import shelve\nshelve.open(p)\n"},
    "W5_subprocess_and_shell": {"curl": "import subprocess\nsubprocess.run(['curl','-o','x',u])\n", "wget": "import subprocess\nsubprocess.check_call('wget -O x '+u, shell=True)\n", "cp": "import os\nos.system('cp a b')\n"},
    "W6_network_egress": {"requests_post_file": "import requests\nrequests.post(u, data=open(p,'rb'))\n", "smtp": "import smtplib\nsmtplib.SMTP('h').sendmail(a,b,c)\n", "s3": "import boto3\nboto3.client('s3').upload_file(a,b,c)\n",
                          "git_push": "import subprocess\nsubprocess.run(['git','push'])\n"},
    "W7_other_serialisers": {"tofile": "a.tofile(p)\n", "write_image": "fig.write_image(p)\n", "plotly_json": "fig.write_json(p)\n", "orc": "df.to_orc(p)\n", "tempfile_write": "import tempfile\nwith tempfile.NamedTemporaryFile(delete=False) as t:\n    t.write(b'x')\n",
                            "mkstemp": "import tempfile,os\nfd,pth=tempfile.mkstemp()\nos.write(fd,b'x')\n", "fileio": "import io\nio.FileIO(p,'w')\n"},
}


@pytest.mark.parametrize("name", sorted(DETECTED))
def test_planted_writer_is_found_by_the_text_scan_and_the_planted_tree_scan(name, tmp_path):
    assert gate._WRITER.search(DETECTED[name]), name
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "planted.py").write_text(DETECTED[name])
    assert "file:src/planted.py" in gate.scan(tmp_path) and "file:src/planted.py" in gate.unrouted(tmp_path)


@pytest.mark.parametrize("name", sorted(CLEAN))
def test_clean_control_is_not_flagged(name, tmp_path):
    assert not gate._WRITER.search(CLEAN[name]), name
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "clean.py").write_text(CLEAN[name])
    assert "file:src/clean.py" not in gate.scan(tmp_path)


@pytest.mark.parametrize("group", [g for g in sorted(MISSED)])
def test_writer_classes_the_scan_must_find(group):
    missed = [k for k, v in MISSED[group].items() if not gate._WRITER.search(v)]
    assert missed == [], missed


# RETIRED (gate stage round 2, Dec 25): the scan now finds every snippet that was missed (that was the fix). Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_the_missed_groups_are_exactly_missed_today_not_a_test_artefact():
    """Every snippet in MISSED really is missed by the current scan (so the xfail pins fail for the stated reason, never for a typo)."""
    assert [k for g in MISSED.values() for k, v in g.items() if gate._WRITER.search(v)] == []


def test_planted_route_client_data_and_package_locators_are_found(tmp_path):
    (tmp_path / "src" / "webapp" / "static").mkdir(parents=True)
    (tmp_path / "src" / "webapp" / "x.py").write_text('R = "/api/zz/export_all"\nS = "/api/zz/" + name\n')
    (tmp_path / "src" / "webapp" / "static" / "z.js").write_text("function f(){ saveAs(blob,'x') }")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "newfile.csv").write_text("a\n1\n")
    (tmp_path / "data" / "raw" / "newdir").mkdir()
    un = set(gate.unrouted(tmp_path))
    assert {"route:/api/zz/export_all", "route:dynamic:src/webapp/x.py", "client:src/webapp/static/z.js", "data:data/raw/newfile.csv", "data:data/raw/newdir"} <= un


@pytest.mark.xfail(strict=True, reason="NOT FLIPPED: the pin is defective as written: `tops` holds ABSOLUTE paths (p.as_posix() of a path under ROOT) and `seen` holds repository-relative ones, so `tops <= seen` cannot hold whatever the scan finds. The substantive claim (V2-G-S1) is verified by test_scan_covers_every_python_tree_that_can_write_relative in tests/test_verify_phase2_gatestage2.py")
def test_scan_covers_every_python_tree_that_can_write():
    seen = {loc[5:] for loc in gate.scan(ROOT) if loc.startswith("file:")}
    tops = {p.as_posix() for d in ("experiments", "benchmarks") for p in (ROOT / d).rglob("*.py") if gate._WRITER.search(p.read_text(errors="ignore"))}
    assert tops and tops <= seen


def test_every_real_repository_writer_is_in_the_inventory():
    text = (ROOT / "src/utils/logging.py").read_text()
    assert "FileHandler" in text
    assert "file:src/utils/logging.py" in gate.inventory_locators()


def test_the_repository_scan_and_inventory_agree_today():
    assert gate.unrouted() == [] and gate.stale() == []


# ---------------------------------------------------------------------------------------------------------------- operation mapping re-derived (39 paths)
INTERNAL = {"route.health_report", "route.health_snapshots", "route.storage_backups_list", "route.health_verify_backup", "writer.route_modules", "writer.ingest", "writer.state", "writer.append_logs", "writer.model_serialisation",
            "writer.signalroute_user_records", "writer.experiment_cache"}
NOT_PROVIDER = {"client.vendor_echarts", "package.webapp_static"}


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. round 5 classifies route.lab_dynamic, route.storage_backup and route.training_archive as internal workflows (V5-F1..F3, amendment A2-001): 23 of 39 paths refuse; corrected in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_thirty_nine_paths_thirteen_allowed_twenty_six_refused_and_the_split_is_re_derived():
    ids = {p.id for p in gate.PATHS}
    assert len(ids) == 39
    refused = {i for i in ids if gs.staged_decision(i).would_refuse}
    assert refused == ids - INTERNAL - NOT_PROVIDER and len(refused) == 26


def test_every_exporting_operation_needs_the_redistribution_or_derived_right_in_the_owner_mapping():
    exporting = {"raw_data_export", "derived_result_export", "redistribution", "repository_bundling", "publication"}
    for pid, ops in gs.PATH_OWNER_OPERATIONS.items():
        if set(ops) & exporting:
            assert gs.GATE_CLASS[pid] == "export", pid
    for pid in INTERNAL:
        assert not set(gs.PATH_OWNER_OPERATIONS[pid]) & exporting, pid


def test_owner_operations_with_no_inventoried_path_are_recorded():
    used = {o for ops in gs.PATH_OWNER_OPERATIONS.values() for o in ops}
    assert set(registry.OWNER_OPERATIONS) - used == {"internal_research", "transformation"}                       # limitation: two of the eleven are evaluated by no path


def test_unknown_and_unregistered_paths_and_datasets_are_denied():
    assert gs.staged_decision("route.nope").would_refuse
    assert gs.staged_decision("route.health_export", ("nope/nothing",)).would_refuse
    assert gs.staged_decision("writer.state", ("nope/nothing",)).would_refuse                                     # internal path: a DECLARED unknown dataset is denied
    assert not gs.staged_decision("writer.state").would_refuse and gs.staged_decision("writer.state").internal_unscoped


def test_internal_unscoped_path_with_declared_unknown_rights_is_refused_for_acquisition():
    d = gs.staged_decision("writer.ingest", ("sec_edgar/companyfacts",))                                          # access yes, retention unknown
    assert d.would_refuse and any(r["operation"] == "retention" for r in d.refusals)
    assert not gs.staged_decision("writer.ingest", ("simulated/fundamentals",)).would_refuse


# RETIRED (gate stage round 3, Dec 25): it asserts writer.ingest.internal_unscoped, which V3-G-C1 reclassified; the no-acquisition-refusal and no-product-caller parts are re-asserted in the new file. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage3.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_acquisition_is_not_evaluated_unless_the_caller_declares_a_dataset_limitation():
    assert gs.staged_decision("writer.ingest").internal_unscoped and not any("acquisition" in str(x) for x in gs.staged_decision("writer.ingest").refusals)
    callers = [p for p in (ROOT / "src").rglob("*.py") if "staged_decision" in p.read_text(errors="ignore") and p.name != "gate_stages.py"]
    assert callers == []                                                                                          # nothing in the product calls the stage-5 decision


def test_declared_datasets_of_a_committed_path_cannot_be_narrowed_by_the_caller():
    assert gs.staged_decision("data.committed_etf_csv").would_refuse
    assert gs.staged_decision("data.committed_etf_csv", ("simulated/fundamentals",)).would_refuse


# RETIRED (gate stage round 2, Dec 25): V2-G-D1 fixed: declared datasets are a floor in check_path too. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_shadow_check_path_has_the_same_replacement_semantics_recorded():
    assert not gate.check_path("data.committed_etf_csv", ("simulated/fundamentals",), "enforce").would_refuse


def test_no_override_parameter_flag_or_environment_variable_exists_anywhere():
    import inspect
    for fn in (gs.staged_decision, gate.check_path, gate.guard, gate.check_bundle, registry.licence_gate, registry.owner_gate):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"override", "force", "bypass", "waive", "operator", "reason", "allow", "ignore"}, (fn.__name__, names)
    for f in ("src/dataplatform/gate.py", "src/dataplatform/gate_stages.py", "src/dataplatform/registry.py"):
        t = (ROOT / f).read_text()
        assert t.count("os.environ") + t.count("getenv") <= 2
    assert gate.MODE_ENV == "QL_DATAPLATFORM_GATE_MODE"


def test_a_registered_row_cannot_say_yes_without_verified_terms():
    with pytest.raises(Exception):
        registry.Licence(redistribution="yes", verified=False)


def test_mode_default_shadow_and_bad_values_are_errors():
    assert gate.current_mode({})["mode"] == "shadow" and gate.current_mode({gate.MODE_ENV: ""})["mode"] == "shadow"
    for v in ("ENFORCE", "Enforce", " enforce", "off", "0", "true", "enforce\n"):
        with pytest.raises(gate.GateError):
            gate.current_mode({gate.MODE_ENV: v})


# ---------------------------------------------------------------------------------------------------------------- activation record
def good(**kw):
    rec = {"activated_on": "2026-12-30", "commit": "a" * 40, "mode": "enforce", "mapping_digest": gs.mapping_digest(), "independent_verifier": "someone-else", "verification_report": "tracking/updates/x.json", "owner_approval_ref": "owner-2026-12-30"}
    rec.update(kw)
    return rec


# RETIRED (gate stage round 2, Dec 25): its well-formed control record has a future date, a nonexistent commit and a nonexistent report, which the validator now (correctly) refuses (V2-G-A1/A2). Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_activation_state_is_inactive_without_a_record_and_for_forged_partial_stale_records(tmp_path):
    assert gs.activation_state(tmp_path)["active"] is False and gs.activation_state()["active"] is False
    (tmp_path / "config").mkdir()
    f = tmp_path / "config" / "gate_activation.json"
    bad = [good(mapping_digest="0" * 64), good(mode="shadow"), good(commit="abc"), good(commit="A" * 40), good(independent_verifier="gate-stage-implementer"), good(activated_on="30-12-2026"), good(activated_on="2026-12-30\n")]
    bad += [{k: v for k, v in good().items() if k != m} for m in gs.ACTIVATION_FIELDS] + [{**good(), "extra": 1}, [], "x", None, 5]
    for rec in bad:
        f.write_text(json.dumps(rec))
        assert gs.activation_state(tmp_path)["active"] is False, rec
    f.write_text("{not json")
    assert gs.activation_state(tmp_path)["active"] is False
    f.write_text(json.dumps(good()))
    assert gs.activation_state(tmp_path)["active"] is True                                                         # a well-formed record is accepted: it is a SCHEMA check


def test_activation_date_must_be_a_real_past_date():
    for d in ("2026-13-45", "9999-12-31"):
        with pytest.raises(gs.GateStageError):
            gs.validate_activation_record(good(activated_on=d))


def test_activation_record_commit_and_report_must_exist():
    with pytest.raises(gs.GateStageError):
        gs.validate_activation_record(good(commit="f" * 40, verification_report="does/not/exist.md"))


def test_implementer_variants_are_not_independent():
    for v in ("Gate-Stage-Implementer", " gate-stage-implementer", "gate-stage-implementer "):
        with pytest.raises(gs.GateStageError):
            gs.validate_activation_record(good(independent_verifier=v))


# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. round 4 wires the validated activation record into gate.current_mode; a FORGED record still changes nothing (test_an_invalid_record_leaves_the_gate_in_shadow).
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_activation_state_is_not_consumed_by_the_gate_so_a_forged_record_changes_no_mode():
    assert gate.current_mode({})["mode"] == "shadow"
    users = [p.as_posix() for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")) if "activation_state" in p.read_text(errors="ignore") and p.name != "gate_stages.py"]
    assert users == []


def test_stage_table_says_stage_4_and_5_are_not_done():
    st = {s["stage"]: s for s in gs.STAGES}
    assert st[4]["status"] == "not_started" and st[5]["status"] == "not_active" and not (ROOT / "config" / "gate_activation.json").exists()


# ---------------------------------------------------------------------------------------------------------------- shadow default over HTTP
# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. round 4: a validated activation record enforces routes; the environment alone still enforces none (test_route_guard_and_precheck_enforce_only_under_an_activation_record).
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_enforce_in_the_environment_changes_no_route_today_shadow_only(monkeypatch):
    from src.webapp import server
    src = (ROOT / "src/webapp/server.py").read_text()
    import re
    assert "shadow_route" in src and not re.search(r"gate\.guard\(|import[^\n]*\bguard\b|current_mode|MODE_ENV", src)
    monkeypatch.setenv(gate.MODE_ENV, "enforce")
    d = gate.shadow_route("/api/health/export")
    assert d is not None and d.mode == "shadow" and d.effective_allowed is True and d.would_refuse is True
    assert server is not None


def test_unknown_inventory_path_in_guard_shadow_never_raises_and_enforce_raises():
    assert gate.guard("route.nope", mode="shadow").would_refuse
    with pytest.raises(registry.LicenceError):
        gate.guard("route.nope", mode="enforce")


def test_git_tracked_activation_file_absent():
    out = subprocess.run(["git", "ls-files", "config/gate_activation.json"], cwd=ROOT, capture_output=True, text=True).stdout
    assert out.strip() == ""
