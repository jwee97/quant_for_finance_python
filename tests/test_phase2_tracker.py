"""scripts/phase2_tracker.py: a separate denominator, the same Verified rules as scripts/tracker.py, and it never writes tracking/requirements.csv."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("phase2_tracker", ROOT / "scripts" / "phase2_tracker.py")
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)

REAL_ORIGINAL = ROOT / "tracking" / "requirements.csv"


def _row(i, **kw):
    base = {c: "" for c in p2.PLAN_COLUMNS}
    base.update(id=i, section="30. Maths", subsection="30.1", text=f"requirement {i}", acceptance_criteria="a", classification="MISSING", workstream="W1", priority="P1", status="Not started")
    base.update(kw)
    return base


def _write_fragment(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=p2.PLAN_COLUMNS)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(p2, "CSV", tmp_path / "p2.csv")
    monkeypatch.setattr(p2, "MD", tmp_path / "p2.md")
    monkeypatch.setattr(p2, "ROOT", tmp_path)
    orig = tmp_path / "orig.csv"
    orig.write_text("id,text\nS17.7.06,Mean-field games.\nS17.7.07,Mean-field control.\n")
    monkeypatch.setattr(p2, "ORIGINAL", orig)
    return tmp_path


def _import(env, rows):
    frag = env / "frag.csv"
    _write_fragment(frag, rows)
    assert p2.main(["import", str(frag)]) == 0


def test_import_keeps_manual_columns_and_covered_rows_are_out_of_the_denominator(env, capsys):
    _import(env, [_row("P30.1.01"), _row("P30.4.01", classification="MISSING", status="Covered by original", overlaps_original="S17.7.06", priority="")])
    p2.main(["set", "P30.1.01", "In progress", "--evidence", "work started"])
    _import(env, [_row("P30.1.01", text="changed text"), _row("P30.4.01", status="Covered by original", overlaps_original="S17.7.06", priority="")])
    rows = p2.read_rows()
    assert rows["P30.1.01"]["status"] == "In progress" and rows["P30.1.01"]["evidence"] == "work started"
    assert "planning column text changed" in rows["P30.1.01"]["limitations"]
    assert len(p2.counted(rows)) == 1
    p2.summary()
    assert "denominator; 'Covered by original' excluded): 1" in capsys.readouterr().out
    assert p2.check() == 0


def test_verified_rules_match_the_main_tracker(env):
    _import(env, [_row("P30.1.01")])
    assert p2.main(["set", "P30.1.01", "Verified"]) == 1, "set refuses Verified"
    upd = env / "u.json"
    upd.write_text(json.dumps([{"section": "P30", "match": "^P30.1.01$", "status": "Verified"}]))
    assert p2.main(["apply", str(upd)]) == 1, "apply without --allow-verified writes nothing"
    assert p2.read_rows()["P30.1.01"]["status"] == "Not started"
    assert p2.main(["apply", str(upd), "--allow-verified"]) == 0
    assert p2.check() == 1, "Verified without evidence, tests and layers is a problem"
    upd.write_text(json.dumps([{"section": "P30", "match": "^P30.1.01$", "status": "Verified", "evidence": "pytest x -> 3 passed", "layers": {k: "yes" for k in p2.LAYERS}}]))
    p2.main(["apply", str(upd), "--allow-verified"])
    assert p2.check() == 1, "still no tests listed"


def test_integrity_rules(env, capsys):
    _import(env, [_row("P30.1.01", overlaps_original="S17.7.06"), _row("P30.1.02", depends_on="P99.9.99"), _row("P30.1.03", overlaps_original="S99.9.99", status="Covered by original", priority=""),
                  _row("P30.1.04", classification="NICE"), _row("P30.1.05", status="Blocked"), _row("bad-id")])
    assert p2.check() == 1
    out = capsys.readouterr().out
    for needle in ("P30.1.01: counted row overlaps", "depends_on unknown id P99.9.99", "S99.9.99 is not a row", "unknown classification", "Blocked needs a reason", "id must look like"):
        assert needle in out


def test_a_covered_row_cannot_be_verified_here(env):
    _import(env, [_row("P30.4.01", status="Covered by original", overlaps_original="S17.7.06", priority="")])
    upd = env / "u.json"
    upd.write_text(json.dumps([{"section": "P30", "match": "^P30.4.01$", "status": "Verified"}]))
    assert p2.main(["apply", str(upd), "--allow-verified"]) == 1


def test_render_writes_the_markdown_and_never_touches_the_original_csv(env):
    before = hashlib.sha256(p2.ORIGINAL.read_bytes()).hexdigest()
    real_before = hashlib.sha256(REAL_ORIGINAL.read_bytes()).hexdigest()
    _import(env, [_row("P30.1.01")])
    p2.render()
    text = p2.MD.read_text()
    assert "SEPARATE denominator" in text and "P30.1.01" in text
    assert hashlib.sha256(p2.ORIGINAL.read_bytes()).hexdigest() == before
    assert hashlib.sha256(REAL_ORIGINAL.read_bytes()).hexdigest() == real_before


def test_the_tool_source_never_opens_the_original_csv_for_writing():
    src = (ROOT / "scripts" / "phase2_tracker.py").read_text()
    assert "ORIGINAL.write" not in src and "ORIGINAL.open(\"w" not in src


def test_excluded_consolidation_rows_are_out_of_the_denominator_need_a_reason_and_are_never_verified(env, capsys):
    _import(env, [_row("P30.1.01"), _row("P30.1.02", status=p2.EXCLUDED)])
    assert len(p2.counted(p2.read_rows())) == 1
    assert p2.check() == 1 and "Excluded — consolidation needs a reason" in capsys.readouterr().out
    frag = env / "frag2.csv"
    with open(frag, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=p2.PLAN_COLUMNS + ["limitations"])
        w.writeheader()
        w.writerow({**_row("P30.1.03", status=p2.EXCLUDED), "limitations": "refactor, adds no capability"})
    assert p2.main(["import", str(frag)]) == 0
    assert p2.read_rows()["P30.1.03"]["limitations"] == "refactor, adds no capability"
    upd = env / "u.json"
    upd.write_text(json.dumps([{"section": "P30", "match": "^P30.1.03$", "status": "Verified"}]))
    assert p2.main(["apply", str(upd), "--allow-verified"]) == 1
    p2.summary()
    assert "Excluded — consolidation: 2 work items" in capsys.readouterr().out


def test_optional_planning_columns_and_a_phase_ii_id_equal_to_an_original_id(env, capsys):
    _import(env, [_row("P30.1.01", related_original="S17.7.06;S99.9.99")])
    assert p2.check() == 1
    assert "related_original S99.9.99 is not a row" in capsys.readouterr().out
    rows = p2.read_rows()
    rows["P30.1.01"]["related_original"] = "S17.7.06"
    p2.write_rows(rows)
    assert p2.check() == 0
    assert p2.read_rows()["P30.1.01"]["related_original"] == "S17.7.06"
