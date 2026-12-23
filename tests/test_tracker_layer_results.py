"""Additive layer-result / evidence-commit metadata of scripts/tracker.py: old update files apply unchanged, the csv is never reinterpreted, the sidecar is validated, audit-layers reports
the right rows, and the committed tracker still passes ``check`` with 474 rows.  Works on a temporary copy of the csv; the repository tracker is only read."""
from __future__ import annotations

import csv
import json
import shutil

import pytest

from scripts import tracker as T

GOOD = {k: "yes" for k in T.LAYERS} | {"empirical": "n/a"}


def _row(rid, status, **layers):
    base = {c: "" for c in T.COLUMNS} | {"id": rid, "section": "5. X", "subsection": "5.1", "text": f"Requirement {rid}.", "status": status} | {k: "yes" for k in T.LAYERS} | layers
    return base


@pytest.fixture()
def tmp_tracker(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CSV", tmp_path / "requirements.csv")
    monkeypatch.setattr(T, "META", tmp_path / "layer_results.json")
    monkeypatch.setattr(T, "MD", tmp_path / "IMPLEMENTATION_TRACKER.md")
    monkeypatch.setattr(T, "git_head", lambda: ("a" * 40, False))
    rows = {r["id"]: r for r in [_row("S05.1.01", "Failed verification"), _row("S05.1.02", "In progress", ui="no"),
                                  _row("S05.1.03", "Verified", empirical="n/a", files="", tests="tests/test_tracker_layer_results.py", evidence="cmd: 1 passed"),
                                  _row("S05.1.04", "Implemented — unverified")]}
    T.write_rows(rows)
    return tmp_path


def _upd(tmp, entries):
    p = tmp / "u.json"
    p.write_text(json.dumps(entries))
    return str(p)


def test_old_update_file_without_new_keys_applies_unchanged_csv_columns(tmp_tracker):
    before = T.read_rows()["S05.1.01"].copy()
    rc = T.apply_updates([_upd(tmp_tracker, [{"section": "S05", "match": "^Requirement S05.1.01", "status": "Failed verification", "evidence": "new text", "layers": GOOD}])])
    assert rc == 0
    after = T.read_rows()["S05.1.01"]
    assert after["evidence"] == "new text" and after["unit_test"] == "yes"
    assert {k: v for k, v in after.items() if k not in ("evidence", "empirical")} == {k: v for k, v in before.items() if k not in ("evidence", "empirical")}
    assert set(T.COLUMNS) == set(csv.DictReader(T.CSV.open()).fieldnames), "no column added to the csv"


def test_layer_results_and_auto_evidence_commit_recorded_in_sidecar_only(tmp_tracker):
    T.apply_updates([_upd(tmp_tracker, [{"section": "S05", "match": "^Requirement S05.1.01", "status": "Failed verification", "layer_results": {"unit_test": "failed", "numerical": "not_assessed", "empirical": "not_applicable"}}])])
    m = T.read_meta()["S05.1.01"]
    assert m["layer_results"] == {"unit_test": "failed", "numerical": "not_assessed", "empirical": "not_applicable"}
    assert m["evidence_commit"] == "a" * 40 and m["evidence_commit_source"] == "apply_head" and len(m["evidence_date"]) == 10
    assert T.read_rows()["S05.1.01"]["unit_test"] == "yes", "the csv cell is not rewritten from the layer result"


def test_explicit_evidence_commit_wins_and_results_merge(tmp_tracker):
    e = {"section": "S05", "match": "^Requirement S05.1.04", "status": "Implemented — unverified"}
    T.apply_updates([_upd(tmp_tracker, [e | {"layer_results": {"backend": "passed"}, "evidence_commit": "deadbeef", "evidence_date": "2026-12-01"}])])
    T.apply_updates([_upd(tmp_tracker, [e | {"layer_results": {"api": "failed"}}])])
    m = T.read_meta()["S05.1.04"]
    assert m["layer_results"] == {"backend": "passed", "api": "failed"}
    assert m["evidence_commit"] == "a" * 40, "the later apply without an explicit commit stamps HEAD"
    T.apply_updates([_upd(tmp_tracker, [e | {"evidence_commit": "deadbeef"}])])
    assert T.read_meta()["S05.1.04"]["evidence_commit_source"] == "explicit"


@pytest.mark.parametrize("bad", [{"unit_test": "ok"}, {"nope": "passed"}])
def test_invalid_layer_results_reject_the_whole_update_and_write_nothing(tmp_tracker, bad):
    rc = T.apply_updates([_upd(tmp_tracker, [{"section": "S05", "match": "^Requirement S05.1.01", "status": "Failed verification", "evidence": "x", "layer_results": bad}])])
    assert rc == 1 and not T.META.exists() and T.read_rows()["S05.1.01"]["evidence"] == ""


def test_verified_still_needs_allow_verified(tmp_tracker):
    rc = T.apply_updates([_upd(tmp_tracker, [{"section": "S05", "match": "^Requirement S05.1.04", "status": "Verified", "layer_results": {"unit_test": "passed"}}])])
    assert rc == 1 and not T.META.exists()


def test_audit_layers_reports_unflagged_lookalikes_and_verified_without_commit(tmp_tracker, capsys):
    T.audit_layers(["--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["ids_non_verified_looking_verified"]["Failed verification"] == ["S05.1.01"]
    assert out["ids_non_verified_looking_verified"]["Implemented — unverified"] == ["S05.1.04"]
    assert "In progress" in out["ids_non_verified_looking_verified"] and out["ids_non_verified_looking_verified"]["In progress"] == [], "a row with a 'no' layer does not look verified"
    assert out["ids_verified_without_evidence_commit"] == ["S05.1.03"]
    T.apply_updates([_upd(tmp_tracker, [{"section": "S05", "match": "^Requirement S05.1.01", "status": "Failed verification", "layer_results": {"unit_test": "failed"}}])])
    capsys.readouterr()
    T.audit_layers(["--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["ids_non_verified_looking_verified"]["Failed verification"] == [], "a recorded failed layer result flags the row"
    assert T.audit_layers(["--strict"]) == 1, "strict exits non-zero while problems remain"


def test_check_validates_sidecar_and_render_adds_section(tmp_tracker, capsys):
    T.write_meta({"S05.1.01": {"layer_results": {"unit_test": "bogus"}}, "S99.9.99": {}})
    assert T.check() == 1
    out = capsys.readouterr().out
    assert "invalid layer result" in out and "unknown requirement S99.9.99" in out
    T.write_meta({"S05.1.01": {"layer_results": {"unit_test": "failed"}, "evidence_commit": "abc123def456", "evidence_commit_source": "explicit"}})
    T.render()
    md = T.MD.read_text()
    assert "## Layer results and evidence commits (additive)" in md and "| S05.1.01 | Failed verification |" in md and "legacy" in md
    assert md.index("## Requirements traceability matrix") < md.index("## Layer results")


def test_repository_tracker_still_passes_check_with_474_rows_and_audit_runs(capsys):
    assert len(T.read_rows()) == 474
    assert T.check() == 0
    assert T.audit_layers([]) == 0
    assert "Verified rows with no recorded evidence_commit" in capsys.readouterr().out


def test_every_existing_update_file_still_parses_and_matches_the_new_keys_schema():
    import glob

    for f in glob.glob(str(T.ROOT / "tracking" / "updates" / "*.json")):
        for e in json.loads(open(f).read()):
            assert "layer_results" not in e or all(k in T.LAYERS and v in T.LAYER_RESULT_VALUES for k, v in e["layer_results"].items())
