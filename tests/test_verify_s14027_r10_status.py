"""INDEPENDENT re-verification (round 10) of S14.0.27 vs amended A-001: the SEALED tombstone path (`src/ml/registry.py::_tombstone_of`) attacked with replays, swaps, truncations and row deletions, with a durable
integrity key and without. Controls pass; pins are strict xfail (fail under --runxfail, flip by decorator removal only).

R10-1 (replay of an older sealed tombstone row of the SAME id): the seal is HMAC(id, status) with no generation, so a validly sealed row written when the id was deleted while CLEAN can be written back over the
current tombstone row of the same id (a database write; the attacker never needs the key, only a copy of the old row). `_tombstone_of` then trusts that row and never consults the surviving sealed
`status_facts` row that says the id was an unvalidated network. A child logged afterwards (or a reader asking for the deleted id) reads `not_applicable` and is formal. Synthetic data only; isolated roots."""
from __future__ import annotations

import pytest

from src.ml.deep import integrity
from tests._r9_status_world import World
from tests.test_verify_s14027_r7_status_integrity import keyfile  # noqa: F401
from tests.test_verify_s14027_r5_surfaces import isolated  # noqa: F401

U = "unvalidated"


def _world(tmp_path, monkeypatch, mode):
    if mode == "nokey":
        monkeypatch.setenv(integrity.ENV, "short")
    else:
        integrity.durable_key()
    return World(tmp_path, monkeypatch)


def _gone_clean_then_unvalidated(w, eid="X"):
    """X is logged as a ridge, deleted (sealed not_applicable, copy kept), logged as an opted-down lstm, deleted again (sealed unvalidated)."""
    w.log(eid, "ridge")
    w.reg.delete_experiment(eid)
    old = w.sql("SELECT validation_status, seal FROM tombstone_status WHERE experiment_id=?", eid)[0]
    w.log(eid, "lstm", "flag")
    w.reg.delete_experiment(eid)
    return old


@pytest.mark.parametrize("mode", ["key", "nokey"])
def test_control_the_second_deletion_of_an_id_seals_unvalidated(tmp_path, monkeypatch, keyfile, mode):
    w = _world(tmp_path, monkeypatch, mode)
    _gone_clean_then_unvalidated(w)
    assert w.reg.tombstone_status("X") == U and w.st("X") == U


@pytest.mark.parametrize("mode", ["key", "nokey"])
def test_control_a_tombstone_row_swapped_between_ids_is_refused(tmp_path, monkeypatch, keyfile, mode):
    w = _world(tmp_path, monkeypatch, mode)
    w.reg.delete_experiment("U"); w.reg.delete_experiment("N")
    n = w.sql("SELECT validation_status, seal FROM tombstone_status WHERE experiment_id='N'")[0]
    w.sql("UPDATE tombstone_status SET validation_status=?, seal=? WHERE experiment_id='U'", n[0], n[1])
    assert w.st("U") == U


@pytest.mark.parametrize("mode", ["key", "nokey"])
@pytest.mark.parametrize("edit", ["truncated_seal", "empty_seal", "forged_status"])
def test_control_a_damaged_tombstone_row_reads_unvalidated(tmp_path, monkeypatch, keyfile, mode, edit):
    w = _world(tmp_path, monkeypatch, mode)
    w.reg.delete_experiment("U")
    q = {"truncated_seal": "UPDATE tombstone_status SET seal=substr(seal,1,10) WHERE experiment_id='U'", "empty_seal": "UPDATE tombstone_status SET seal='', validation_status='not_applicable' WHERE experiment_id='U'",
         "forged_status": "UPDATE tombstone_status SET validation_status='not_applicable' WHERE experiment_id='U'"}[edit]
    w.sql(q)
    assert w.st("U") == U


@pytest.mark.parametrize("mode", ["key", "nokey"])
def test_control_deleting_both_tombstone_rows_keeps_the_sealed_facts_reading(tmp_path, monkeypatch, keyfile, mode):
    w = _world(tmp_path, monkeypatch, mode)
    w.reg.delete_experiment("U")
    w.sql("DELETE FROM experiment_tombstones WHERE experiment_id='U'"); w.sql("DELETE FROM tombstone_status WHERE experiment_id='U'")
    w.log("D", "ridge", parent_id="U")
    assert w.st("D") == U and not w.formal("D")


@pytest.mark.xfail(strict=True, reason="R10-1: a validly sealed OLDER tombstone row of the same id (status not_applicable) written back over the current one is trusted; the surviving sealed status_facts row (unvalidated network) is never consulted")
def test_pin_replay_of_an_older_sealed_tombstone_row_does_not_launder_the_deleted_id(tmp_path, monkeypatch, keyfile):
    w = _world(tmp_path, monkeypatch, "key")
    old = _gone_clean_then_unvalidated(w)
    w.sql("UPDATE tombstone_status SET validation_status=?, seal=? WHERE experiment_id='X'", old[0], old[1])
    assert w.reg.tombstone_status("X") == U and w.st("X") == U


@pytest.mark.xfail(strict=True, reason="R10-1: the child of the replayed id reads not_applicable and formal (every consumer), though the parent was an opted-down network")
def test_pin_a_child_logged_after_the_replay_is_not_formal(tmp_path, monkeypatch, keyfile):
    w = _world(tmp_path, monkeypatch, "key")
    old = _gone_clean_then_unvalidated(w)
    w.sql("UPDATE tombstone_status SET validation_status=?, seal=? WHERE experiment_id='X'", old[0], old[1])
    w.log("C", "ridge", parent_id="X")
    assert w.st("C") == U and not w.formal("C")
