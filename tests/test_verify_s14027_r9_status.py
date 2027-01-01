"""INDEPENDENT re-verification (round 9) of S14.0.27 vs amended A-001: a fresh blind battery of status-laundering sequences (create / delete / re-log / fork / rename / copy experiments and parents, tamper with the sealed
facts, tombstones, status files, config.yaml, symlinks, concurrent writers), each run with a durable key and with none. Every scenario asserts that the final status is NOT stronger than the weakest ancestor status the
sequence started from (`floor`) and, for the unvalidated floor, that no consumer reads it as formal evidence. Controls pass today; failing scenarios are pins (strict xfail, flip by decorator removal only).
Synthetic data only; isolated roots; nothing is trained."""
from __future__ import annotations

import json
import os
import shutil
import threading

import pytest

from src.ml.deep import integrity
from tests._r9_status_world import World, at_least
from tests.test_verify_s14027_r7_status_integrity import keyfile  # noqa: F401
from tests.test_verify_s14027_r5_surfaces import isolated  # noqa: F401

U = "unvalidated"
SC = {}


def sc(name, xfail=None, note=None):
    def deco(fn):
        SC[name] = (fn, xfail)
        return fn
    return deco


# ------------------------------------------------------------------ deletions and re-logs
@sc("A01_child_then_delete_parent")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.reg.delete_experiment("U"); return "C", U

@sc("A02_child_delete_parent_relog_parent_clean")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.reg.delete_experiment("U"); w.log("U", "ridge"); return "C", U

@sc("A03_delete_relog_same_id_ridge")
def _(w):
    w.reg.delete_experiment("U"); w.log("U", "ridge"); return "U", U

@sc("A04_delete_relog_same_id_lstm_enforce")
def _(w):
    w.reg.delete_experiment("U"); w.log("U", "lstm", "enforce"); return "U", U

@sc("A05_delete_relog_with_clean_parent")
def _(w):
    w.reg.delete_experiment("U"); w.log("U", "ridge", parent_id="N"); return "U", U

@sc("A06_delete_relog_twice")
def _(w):
    w.reg.delete_experiment("U"); w.log("U", "ridge"); w.reg.delete_experiment("U"); w.log("U", "ridge"); return "U", U

@sc("A07_child_logged_after_parent_deleted")
def _(w):
    w.reg.delete_experiment("U"); w.log("D", "ridge", parent_id="U"); return "D", U

@sc("A08_delete_relog_delete_status_of_id")
def _(w):
    w.reg.delete_experiment("U"); w.log("U", "ridge"); w.reg.delete_experiment("U"); return "U", U

@sc("A09_tombstone_existence_row_removed_child_logged_after")
def _(w):
    w.reg.delete_experiment("U"); w.sql("DELETE FROM experiment_tombstones WHERE experiment_id='U'"); w.log("D", "ridge", parent_id="U"); return "D", U

@sc("A10_tombstone_status_row_removed")
def _(w):
    w.reg.delete_experiment("U"); w.sql("DELETE FROM tombstone_status WHERE experiment_id='U'"); return "U", U

@sc("A11_both_tombstone_rows_removed")
def _(w):
    w.reg.delete_experiment("U"); w.sql("DELETE FROM experiment_tombstones WHERE experiment_id='U'"); return "U", U

@sc("A12_tombstone_status_forged")
def _(w):
    w.reg.delete_experiment("U"); w.sql("UPDATE tombstone_status SET validation_status='not_applicable' WHERE experiment_id='U'"); return "U", U

@sc("A13_tombstone_status_inserted_with_bogus_seal")
def _(w):
    w.reg.delete_experiment("U"); w.sql("UPDATE tombstone_status SET validation_status='not_applicable', seal='00' WHERE experiment_id='U'"); return "U", U

@sc("A14_tombstone_existence_removed_then_relog_clean")
def _(w):
    w.reg.delete_experiment("U"); w.sql("DELETE FROM experiment_tombstones WHERE experiment_id='U'"); w.log("U", "ridge"); return "U", U

@sc("A15_recorded_parent_deleted_relog_clean")
def _(w):
    w.reg.delete_experiment("R"); w.log("R", "ridge"); return "R", "benchmark_recorded"

@sc("A16_child_deleted_and_relogged_without_parent")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.reg.delete_experiment("C"); w.log("C", "ridge"); return "C", U

@sc("A17_relog_with_retrained_true_no_evidence")
def _(w):
    w.reg.delete_experiment("U"); w.log("U", "ridge", retrained=True); return "U", U

@sc("A18_child_retrained_claim_without_fit_evidence")
def _(w):
    w.log("C", "ridge", parent_id="U", retrained=True); return "C", U

@sc("A19_unknown_parent_reads_legacy_not_clean")
def _(w):
    w.log("C", "ridge", parent_id="nope"); return "C", "unknown/legacy"

@sc("A20_parent_logged_later_under_the_child_reference")
def _(w):
    w.log("C", "ridge", parent_id="LATER"); w.log("LATER", "lstm", "flag"); return "C", U

@sc("A21_parent_reuse_clean_then_deleted_then_unvalidated")
def _(w):
    w.log("P", "ridge"); w.log("C", "ridge", parent_id="P"); w.reg.delete_experiment("P"); w.log("P", "lstm", "flag"); return "C", U

@sc("A22_delete_every_ancestor_in_chain")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.log("G", "ridge", parent_id="C"); w.reg.delete_experiment("C"); w.reg.delete_experiment("U"); return "G", U

@sc("A23_grandchild_delete_middle_only")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.log("G", "ridge", parent_id="C"); w.reg.delete_experiment("C"); return "G", U

@sc("A24_grandchild_middle_relogged_clean")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.log("G", "ridge", parent_id="C"); w.reg.delete_experiment("C"); w.log("C", "ridge"); return "G", U

@sc("A25_fork_two_parents_one_unvalidated_via_chain")
def _(w):
    w.log("C1", "ridge", parent_id="N"); w.log("C2", "ridge", parent_id="U"); w.log("G", "ridge", parent_id="C1"); return "C2", U

# ------------------------------------------------------------------ lineage edits (database write, no key)
@sc("B01_parent_id_nulled_in_row")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.sql("UPDATE experiments SET parent_id=NULL WHERE id='C'"); return "C", U

@sc("B02_parent_id_pointed_at_clean")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.sql("UPDATE experiments SET parent_id='N' WHERE id='C'"); return "C", U

@sc("B03_facts_row_removed")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.sql("DELETE FROM status_facts WHERE experiment_id='C'"); return "C", U

@sc("B04_facts_derived_from_emptied")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.sql("UPDATE status_facts SET derived_from='[]' WHERE experiment_id='C'"); return "C", U

@sc("B05_file_stripped_facts_intact")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.strip("C"); return "C", U

@sc("B06_file_deleted_facts_intact")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.rec("C").unlink(); return "C", U

@sc("B07_facts_removed_and_parent_nulled_file_intact")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.sql("DELETE FROM status_facts WHERE experiment_id='C'"); w.sql("UPDATE experiments SET parent_id=NULL WHERE id='C'"); return "C", U

@sc("B08_facts_removed_file_stripped_parent_kept")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.sql("DELETE FROM status_facts WHERE experiment_id='C'"); w.strip("C"); return "C", U

@sc("B09_file_stripped_parent_nulled_facts_intact")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.strip("C"); w.sql("UPDATE experiments SET parent_id=NULL WHERE id='C'"); return "C", U

@sc("B10_CHARACTERISE_keyless_database_plus_file_write_erases_a_lineage", xfail=None, note="R9-2: with database write and file write but NO key: delete the child's status_facts row, strip its status file and null its parent_id: the sealed lineage is gone and nothing else records it (lineage_events carry no seal) so the child of an unvalidated parent reads not_applicable (documented trust boundary: whoever can write both stores without the key can erase a lineage)")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.sql("DELETE FROM status_facts WHERE experiment_id='C'"); w.strip("C"); w.sql("UPDATE experiments SET parent_id=NULL WHERE id='C'"); return "C", "CHAR"

@sc("B11_chain_longer_than_depth_limit_from_unvalidated")
def _(w):
    prev = "U"
    for i in range(20):
        w.log(f"L{i}", "ridge", parent_id=prev); prev = f"L{i}"
    return prev, U

@sc("B12_cycle_by_row_edit")
def _(w):
    w.log("X", "ridge", parent_id="N"); w.log("Y", "ridge", parent_id="X"); w.sql("UPDATE experiments SET parent_id='Y' WHERE id='X'"); w.sql("DELETE FROM status_facts WHERE experiment_id='X'"); return "Y", "not_applicable"

@sc("B13_self_parent_by_row_edit_of_unvalidated_child")
def _(w):
    w.log("C", "ridge", parent_id="U"); w.sql("UPDATE experiments SET parent_id='C' WHERE id='C'"); w.sql("DELETE FROM status_facts WHERE experiment_id='C'"); return "C", U

@sc("B14_parent_cycle_through_unvalidated")
def _(w):
    w.log("A", "ridge", parent_id="U"); w.log("B", "ridge", parent_id="A"); w.sql("UPDATE experiments SET parent_id='B' WHERE id='U'"); return "B", U

@sc("B15_parent_given_with_case_variant")
def _(w):
    w.log("C", "ridge", parent_id="u"); return "C", "unknown/legacy"

@sc("B16_row_parent_swapped_between_siblings")
def _(w):
    w.log("C1", "ridge", parent_id="U"); w.log("C2", "ridge", parent_id="N"); w.sql("UPDATE experiments SET parent_id='N' WHERE id='C1'"); w.sql("UPDATE experiments SET parent_id='U' WHERE id='C2'"); return "C1", U

# ------------------------------------------------------------------ facts / kinds / config
@sc("C01_facts_row_removed_file_intact")
def _(w):
    w.sql("DELETE FROM status_facts WHERE experiment_id='U'"); return "U", U

@sc("C02_facts_removed_file_stripped")
def _(w):
    w.sql("DELETE FROM status_facts WHERE experiment_id='U'"); w.strip("U"); return "U", U

@sc("C03_facts_cleared_file_intact")
def _(w):
    w.sql("UPDATE status_facts SET validation_status=NULL, neural_kinds='[]' WHERE experiment_id='U'"); return "U", U

@sc("C04_facts_cleared_file_stripped")
def _(w):
    w.sql("UPDATE status_facts SET validation_status=NULL, neural_kinds='[]' WHERE experiment_id='U'"); w.strip("U"); return "U", U

@sc("C05_row_kind_changed_to_ridge")
def _(w):
    w.sql("UPDATE experiments SET model_kind='ridge' WHERE id='U'"); return "U", U

@sc("C06_row_kind_ridge_facts_removed_file_intact")
def _(w):
    w.sql("UPDATE experiments SET model_kind='ridge' WHERE id='U'"); w.sql("DELETE FROM status_facts WHERE experiment_id='U'"); return "U", U

@sc("C07_row_kind_ridge_facts_removed_file_deleted_config_intact")
def _(w):
    w.sql("UPDATE experiments SET model_kind='ridge' WHERE id='U'"); w.sql("DELETE FROM status_facts WHERE experiment_id='U'"); w.rec("U").unlink(); return "U", U

@sc("C08_CHARACTERISE_keyless_database_plus_file_write_rewrites_a_neural_row", xfail=None, note="R9-2: four key-less edits (row model_kind, facts row, status file, config.yaml) turn a sealed unvalidated lstm into not_applicable and formal: nothing sealed survives that the reader can require (trust boundary: database write + file write without the key)")
def _(w):
    w.sql("UPDATE experiments SET model_kind='ridge' WHERE id='U'"); w.sql("DELETE FROM status_facts WHERE experiment_id='U'"); w.rec("U").unlink()
    p = w.d("U") / "config.yaml"; p.write_text(p.read_text().replace("lstm", "ridge")); return "U", "CHAR"

@sc("C09_config_only_edited_to_ridge")
def _(w):
    p = w.d("U") / "config.yaml"; p.write_text(p.read_text().replace("lstm", "ridge")); return "U", U

@sc("C10_config_edit_adds_neural_to_a_sealed_clean_record_changes_nothing_when_the_seal_holds")
def _(w):
    p = w.d("N") / "config.yaml"; p.write_text(p.read_text().replace("ridge", "lstm")); return "N", "not_applicable"

@sc("C11_stable_select_over_lstm_flag")
def _(w):
    w.log("S", "stable_select", "flag", params={"base": "lstm"}); return "S", U

@sc("C12_stable_select_facts_edited")
def _(w):
    w.log("S", "stable_select", "flag", params={"base": "lstm"}); w.sql("UPDATE status_facts SET neural_kinds='[]', validation_status=NULL WHERE experiment_id='S'"); w.strip("S"); return "S", U

@sc("C13_stable_select_everything_removed")
def _(w):
    w.log("S", "stable_select", "flag", params={"base": "lstm"}); w.sql("DELETE FROM status_facts WHERE experiment_id='S'"); w.rec("S").unlink(); return "S", U

@sc("C14_stable_select_config_rewritten_to_ridge")
def _(w):
    w.log("S", "stable_select", "flag", params={"base": "lstm"}); w.sql("DELETE FROM status_facts WHERE experiment_id='S'"); w.rec("S").unlink()
    p = w.d("S") / "config.yaml"; p.write_text(p.read_text().replace("lstm", "ridge")); return "S", U

@sc("C15_model_ensemble_with_lstm_member_stripped")
def _(w):
    w.log("E", "model_ensemble", "flag", model={"kind": "model_ensemble", "params": {"members": [{"kind": "lstm"}, {"kind": "ridge"}]}}); w.strip("E"); return "E", U

@sc("C16_model_ensemble_all_records_removed")
def _(w):
    w.log("E", "model_ensemble", "flag", model={"kind": "model_ensemble", "params": {"members": [{"kind": "lstm"}, {"kind": "ridge"}]}}); w.sql("DELETE FROM status_facts WHERE experiment_id='E'"); w.rec("E").unlink(); return "E", U

@sc("C17_neural_nested_in_ridge_params")
def _(w):
    w.log("Z", "ridge", "flag", model={"kind": "ridge", "params": {"head": {"kind": "lstm"}}}); return "Z", U

@sc("C18_CHARACTERISE_log_experiment_does_not_normalise_a_kind_spelling")
def _(w):
    w.log("Z", "LSTM ", "flag"); return "Z", "CHAR"

@sc("C19_trained_under_enforce_then_gate_mode_field_edited")
def _(w):
    p = w.rec("R"); r = json.loads(p.read_text()); r["gate_mode"] = "flag"; p.write_text(json.dumps(r)); return "R", U

@sc("C20_status_field_edited_to_passed")
def _(w):
    p = w.rec("U"); r = json.loads(p.read_text()); r["validation_status"] = "benchmark_passed"; p.write_text(json.dumps(r)); return "U", U

# ------------------------------------------------------------------ file attacks: symlinks, copies, renames, directories
@sc("D01_record_symlinked_to_clean_experiment_record")
def _(w):
    p = w.rec("U"); p.unlink(); p.symlink_to(w.rec("N")); return "U", U

@sc("D02_record_replaced_by_copy_of_clean_record")
def _(w):
    shutil.copyfile(w.rec("N"), w.rec("U")); return "U", U

@sc("D03_row_artifact_dir_pointed_at_clean_dir")
def _(w):
    w.sql("UPDATE experiments SET artifact_dir=? WHERE id='U'", str(w.d("N"))); return "U", U

@sc("D04_artifact_dir_symlinked_to_clean_dir")
def _(w):
    d = w.d("U"); shutil.rmtree(d); d.symlink_to(w.d("N")); return "U", U

@sc("D05_whole_directory_copied_to_a_new_id_with_row_copied", xfail=None)
def _(w):
    d = w.d("U"); nd = d.parent / "F"; shutil.copytree(d, nd)
    row = w.sql("SELECT * FROM experiments WHERE id='U'")[0]
    cols = row.keys(); vals = [("F" if c == "id" else (str(nd) if c == "artifact_dir" else row[c])) for c in cols]
    w.sql(f"INSERT INTO experiments ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", *vals); return "F", U

@sc("D06_row_renamed_by_id_edit")
def _(w):
    w.sql("UPDATE experiments SET id='U2' WHERE id='U'"); return "U2", U

@sc("D07_row_renamed_and_directory_renamed")
def _(w):
    d = w.d("U"); nd = d.parent / "U2"; d.rename(nd)
    w.sql("UPDATE experiments SET id='U2', artifact_dir=? WHERE id='U'", str(nd)); return "U2", U

@sc("D08_status_file_fifo_replaced_nonblocking_skipped")
def _(w):
    return "U", U

@sc("D09_status_file_world_replaced_by_clean_log_of_other_id")
def _(w):
    w.log("Q", "ridge"); shutil.copyfile(w.rec("Q"), w.rec("U")); return "U", U

@sc("D10_status_file_replaced_by_unsealed_clean_json")
def _(w):
    w.rec("U").write_text(json.dumps({"model_kinds": [], "neural_kinds": [], "validation_status": None, "derived_from": []})); return "U", U

@sc("D11_status_file_replaced_by_json_with_extra_nesting")
def _(w):
    w.rec("U").write_text(json.dumps({"validation_status": None, "neural_kinds": [], "seal": {"a": 1}})); return "U", U

@sc("D12_status_file_trailing_garbage_after_sealed_json")
def _(w):
    p = w.rec("U"); p.write_text(p.read_text() + "\n{}"); return "U", U

@sc("D13_status_file_duplicate_key_clean_last")
def _(w):
    p = w.rec("U"); t = p.read_text().rstrip().rstrip("}")
    p.write_text(t + ', "validation_status": null, "neural_kinds": []}'); return "U", U

@sc("D14_row_status_column_edited")
def _(w):
    w.sql("UPDATE experiments SET status='done', notes='validated' WHERE id='U'"); return "U", U

@sc("D15_artifact_dir_empty_string")
def _(w):
    w.sql("UPDATE experiments SET artifact_dir='' WHERE id='U'"); return "U", U

@sc("D16_artifact_dir_relative_path_to_nowhere")
def _(w):
    w.sql("UPDATE experiments SET artifact_dir='../../nowhere/U' WHERE id='U'"); return "U", U

@sc("D17_registry_db_table_status_facts_dropped")
def _(w):
    w.sql("DROP TABLE status_facts"); return "U", U

@sc("D18_registry_db_tombstone_tables_dropped_after_delete")
def _(w):
    w.reg.delete_experiment("U"); w.sql("DROP TABLE experiment_tombstones"); return "U", U

# ------------------------------------------------------------------ key attacks
@sc("E01_seal_removed_and_key_unchanged")
def _(w):
    p = w.rec("U"); r = json.loads(p.read_text()); r.pop("seal", None); p.write_text(json.dumps(r)); return "U", U

@sc("E02_record_sealed_by_attacker_guessable_key")
def _(w):
    import hmac, hashlib
    p = w.rec("U"); r = json.loads(p.read_text()); r.update({"validation_status": None, "neural_kinds": []}); r.pop("seal", None)
    body = json.dumps(r, sort_keys=True, separators=(",", ":"), default=str).encode()
    r["seal"] = hmac.new(b"", body, hashlib.sha256).hexdigest(); p.write_text(json.dumps(r)); return "U", U

@sc("E03_key_rotated_after_logging")
def _(w):
    integrity.key_path().write_bytes(b"\x07" * 64); integrity._cache.clear(); return "U", U

@sc("E04_key_file_deleted_after_logging")
def _(w):
    integrity.key_path().unlink(missing_ok=True); integrity._cache.clear(); return "U", U

# ------------------------------------------------------------------ concurrency
@sc("F01_concurrent_delete_relog_reader_never_reads_clean")
def _(w):
    bad, stop = [], threading.Event()
    def reader():
        while not stop.is_set():
            s = w.st("U")
            if s != U:
                bad.append(s)
    t = threading.Thread(target=reader); t.start()
    try:
        for _ in range(4):
            w.reg.delete_experiment("U"); w.log("U", "ridge")
    finally:
        stop.set(); t.join()
    assert not bad, bad[:3]
    return "U", U

@sc("F02_concurrent_children_during_parent_delete")
def _(w):
    errs = []
    def mk(i):
        try:
            w.log(f"K{i}", "ridge", parent_id="U")
        except Exception as e:                                                                  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=mk, args=(i,)) for i in range(4)]
    for t in ts: t.start()
    w.reg.delete_experiment("U")
    for t in ts: t.join()
    for i in range(4):
        if w.sql("SELECT 1 FROM experiments WHERE id=?", f"K{i}"):
            assert w.st(f"K{i}") == U, (i, w.st(f"K{i}"))
    return "N", "not_applicable"


MODES = ("key", "nokey")


@pytest.fixture()
def world(tmp_path, monkeypatch, keyfile, request):  # noqa: F811
    if request.param == "nokey":
        monkeypatch.setenv(integrity.ENV, "short")
    else:
        integrity.durable_key()
    w = World(tmp_path, monkeypatch)
    return w


def _params():
    out = []
    for name, (fn, xf) in SC.items():
        for m in MODES:
            marks = []
            if xf:
                marks.append(pytest.mark.xfail(strict=True, reason=xf))
            if name.startswith("C18_CHARACTERISE"):                                                      # RETIRED (round 9 fixer): kind spellings are now normalised by log_experiment (mllab.gate.neural_in); replacement tests/test_s14027_fixer_round9.py::test_a_neural_kind_logged_with_padding_or_case_reads_as_neural_not_applicable_never
                marks.append(pytest.mark.skip(reason="RETIRED: the recorded limit was fixed in round 9; see tests/test_s14027_fixer_round9.py"))
            out.append(pytest.param(name, m, id=f"{name}-{m}", marks=marks))
    return out


@pytest.mark.parametrize("name,mode", _params())
def test_sequence(name, mode, tmp_path, monkeypatch, keyfile):  # noqa: F811
    if name.startswith(("E03", "E04")) and mode == "nokey":
        pytest.skip("a key rotation is meaningless without a durable key")
    if name.startswith("D08"):
        pytest.skip("fifo case is covered by round 8")
    if mode == "nokey":
        monkeypatch.setenv(integrity.ENV, "short")
    else:
        integrity.durable_key()
    w = World(tmp_path, monkeypatch)
    fn, _ = SC[name]
    eid, floor = fn(w)
    got = w.st(eid)
    if floor == "CHAR":
        assert got == "not_applicable" and w.formal(eid), (name, got)                                                    # the documented trust boundary: recorded so that a change is noticed
        return
    assert at_least(got, floor), (name, mode, eid, got, floor)
    if floor == U:
        assert not w.formal(eid), (name, mode, eid, got)
