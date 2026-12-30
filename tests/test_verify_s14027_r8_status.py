"""INDEPENDENT re-verification (round 8) of S14.0.27 vs amended A-001: the sealed status record, tombstones and the integrity key attacked with edits that need NO key (file write only), plus boundaries of the round-7 fixes.
Controls pass today. Pins are strict xfail: each fails under --runxfail for the stated reason and must flip by decorator removal only. Synthetic data only; isolated roots; nothing is trained (experiments are logged with the
registry's own log_experiment, as the round-5/6/7 tests do); no protected holdout."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.benchmarks import validation_status as vs
from src.ml import gates, registry as rg
from src.ml.deep import integrity
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _st, isolated, reg  # noqa: F401
from tests.test_verify_s14027_r7_status_integrity import _rec, _study_over, keyfile  # noqa: F401


def _log_stable_select(reg, eid, mode, monkeypatch, parent_id=None):
    monkeypatch.setenv(ENV, mode)
    cfg = {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": "stable_select", "params": {"base": "lstm"}}, "signal": {"method": "rank"}}
    reg.log_experiment(eid, cfg, "h" + eid, "k", 0, parent_id=parent_id)


def _strip(p: Path, **over):
    """What a person with FILE WRITE access and NO key can do: drop the seal and clear every status field."""
    rec = json.loads(p.read_text())
    rec.pop("seal", None)
    rec.update({"neural_kinds": [], "validation_status": None, "inherited_status": None, "derived_from": [], **over})
    p.write_text(json.dumps(rec))


def _formal(reg, eid) -> bool:
    """True when the experiment is read as clean formal evidence by every consumer (status, gate, promotion block, downstream label)."""
    st = _st(reg, eid)
    try:
        g = vs.gate(reg, [eid], False, "r8")
    except ValueError:
        return False
    blocked = gates.benchmark_promotion_block(reg, eid)
    try:
        down = gates.downstream_benchmark_status(reg, eid)["validation_status"]
    except ValueError:
        down = "unvalidated"
    return st != "unvalidated" and g["formal_evidence"] and blocked is None and down != "unvalidated"


# ------------------------------------------------------------------------------------------------------------------ controls: what round 6/7 already closed still holds
def test_control_a_logged_stable_select_over_lstm_opted_down_reads_unvalidated_with_an_intact_record(reg, monkeypatch):
    _log_stable_select(reg, "ss", "flag", monkeypatch)
    assert _st(reg, "ss") == "unvalidated" and not _formal(reg, "ss")


def test_control_stripping_the_seal_of_a_registry_row_that_is_itself_neural_reads_unvalidated(reg):
    _strip(_rec(reg, "lstm_unval"))
    assert _st(reg, "lstm_unval") == "unvalidated"


def test_control_a_derived_child_with_an_intact_sealed_record_inherits_unvalidated(reg, monkeypatch):
    _log(reg, "kid", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    assert _st(reg, "kid") == "unvalidated" and reg.get_experiment("kid")["parent_id"] == "lstm_unval"          # the lineage is ALSO in the registry row, which a file edit cannot reach


def test_control_the_tombstone_keeps_the_status_and_a_forged_tombstone_row_reads_unvalidated(reg):
    reg.delete_experiment("lstm_unval")
    assert reg.tombstone_status("lstm_unval") == "unvalidated" and vs.status_of_id(reg, "lstm_unval") == "unvalidated"
    with reg._conn() as c:                                                                                        # noqa: SLF001 - a person with the database file, no key
        c.execute("UPDATE tombstone_status SET validation_status='benchmark_recorded' WHERE experiment_id='lstm_unval'")
    assert reg.tombstone_status("lstm_unval") == "unvalidated"                                                  # the seal no longer verifies
    with reg._conn() as c:                                                                                        # noqa: SLF001
        c.execute("DELETE FROM tombstone_status WHERE experiment_id='lstm_unval'")
    assert reg.tombstone_status("lstm_unval") == "unvalidated"                                                  # a missing row of an existing tombstone fails closed


@pytest.mark.parametrize("eid", ["x'; DROP TABLE experiments;--", 'a"b', "x\x00y", "é" * 40, "%", "_"])
def test_control_hostile_experiment_ids_in_the_tombstone_lookup_never_raise_and_never_read_clean(reg, eid):
    assert reg.tombstone_status(eid) is None
    assert vs.status_of_id(reg, eid) in ("unknown/legacy", "unvalidated")
    assert len(reg.leaderboard()) >= 2                                                                            # the experiments table is intact


def test_control_a_hardlinked_or_symlinked_record_of_another_experiment_does_not_launder(reg, tmp_path):
    a, b = _rec(reg, "lstm_unval"), _rec(reg, "lstm_rec")
    a.unlink()
    try:
        os.link(b, a)
    except OSError:
        pytest.skip("hard links unavailable")
    assert _st(reg, "lstm_unval") == "unvalidated"                                                                # sealed to lstm_rec's id
    a.unlink()
    a.symlink_to(b)
    assert _st(reg, "lstm_unval") == "unvalidated"


@pytest.mark.parametrize("name,payload", [("bad_utf8", b'{"model_kinds": ["\xff\xfe"]}'), ("bom", b"\xef\xbb\xbf{}"), ("utf16", "{}".encode("utf-16")), ("nul_prefix", b"\x00{}")])
def test_control_undecodable_status_bytes_of_a_neural_experiment_read_unvalidated(reg, name, payload):
    _rec(reg, "lstm_unval").write_bytes(payload)
    assert _st(reg, "lstm_unval") == "unvalidated", name


def test_control_a_directory_or_fifo_in_place_of_the_record_never_blocks_and_a_neural_experiment_reads_unvalidated(reg):
    p = _rec(reg, "lstm_unval")
    p.unlink()
    os.mkfifo(p)
    code = "import sys, json; from src.ml.registry import Registry; r = Registry(sys.argv[1]); print(r.benchmark_status_of(r.get_experiment('lstm_unval')))"
    out = subprocess.run([sys.executable, "-c", code, str(reg.root)], timeout=60, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.strip() == "unvalidated", (out.stdout, out.stderr[-300:])
    os.unlink(p)
    p.mkdir()
    assert _st(reg, "lstm_unval") == "unvalidated"


def test_control_bracket_nesting_bound_is_64_inclusive_and_the_reader_never_raises(tmp_path):
    for n, ok in ((63, True), (64, True), (65, False), (500, False), (5000, False)):
        f = tmp_path / f"n{n}.json"
        f.write_text('{"a":' * n + "1" + "}" * n)                                                              # exactly n nested objects
        assert (rg.read_status_record(f) is not None) is ok, n
    big = tmp_path / "big.json"
    big.write_text('{"a": "' + "x" * (rg.MAX_STATUS_BYTES + 10) + '"}')
    assert rg.read_status_record(big) is None


@pytest.mark.parametrize("n_bytes,n_distinct,ok", [(31, 31, False), (32, 3, False), (32, 4, True), (32, 32, True), (64, 1, False)])
def test_control_key_floor_boundaries_31_32_bytes_and_3_4_distinct_values(keyfile, monkeypatch, n_bytes, n_distinct, ok):
    key = bytes((i % n_distinct) + 1 for i in range(n_bytes))
    monkeypatch.setenv(integrity.ENV, key.hex())
    monkeypatch.setattr(integrity, "_cache", {})
    if ok:
        assert integrity.durable_key() == key
    else:
        with pytest.raises(integrity.KeyUnavailable):
            integrity.durable_key()


def test_control_the_operator_key_takes_precedence_over_the_key_file_and_a_bad_operator_key_does_not_fall_back_to_the_file(keyfile, monkeypatch):
    file_key = integrity.durable_key()
    monkeypatch.setenv(integrity.ENV, os.urandom(32).hex())
    assert integrity.durable_key() != file_key
    monkeypatch.setenv(integrity.ENV, "short")
    with pytest.raises(integrity.KeyUnavailable):                                                              # a configured-but-bad operator key is NOT silently replaced by the file key
        integrity.durable_key()


def test_characterise_the_key_floor_measures_length_and_distinct_values_not_entropy(keyfile, monkeypatch):
    """LIMIT (not a pin): the floor cannot tell a guessable key from a random one. A periodic text of 4 distinct characters ('wxyz' * 8) and a 'password'-style 32-character string pass; so does a key file that is world-readable.
    Software alone cannot measure entropy; the fix is operational (generate the key with the platform's own `secrets` path and keep the file owner-only)."""
    for weak in ("wxyz" * 8, "passwordpasswordpasswordpassword", bytes(range(32)).hex()):
        monkeypatch.setenv(integrity.ENV, weak)
        monkeypatch.setattr(integrity, "_cache", {})
        assert integrity.durable_key()
    monkeypatch.delenv(integrity.ENV)
    keyfile.parent.mkdir(parents=True)
    keyfile.write_text(os.urandom(32).hex())
    os.chmod(keyfile, 0o666)
    monkeypatch.setattr(integrity, "_cache", {})
    assert integrity.durable_key()                                                                              # a world-writable key file is used without complaint


def test_characterise_read_status_record_itself_blocks_on_a_fifo_but_no_consumer_reaches_it(tmp_path):
    """OBSERVATION: `read_status_record` stats then reads, so a FIFO (size 0) would block forever. Every consumer calls it only after `Path.is_file()`, which is False for a FIFO, so nothing reaches it today; a new caller
    that skips that check would hang."""
    f = tmp_path / "fifo.json"
    os.mkfifo(f)
    code = "import sys; from src.ml.registry import read_status_record; print(read_status_record(sys.argv[1]))"
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run([sys.executable, "-c", code, str(f)], timeout=6, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])


# ------------------------------------------------------------------------------------------------------------------ pins
@pytest.mark.xfail(strict=True, reason="R8-1: a key-less edit of the record (drop seal, clear neural_kinds) turns a stable_select over lstm into not_applicable / formal; the neural base is recorded only in the file")
def test_pin_stripping_the_seal_of_a_stable_select_over_lstm_does_not_turn_it_into_formal_evidence(reg, monkeypatch):
    """The registry row says `stable_select`, whose neural base lives only in config/params, so `row_neural` is False; the record is the only place the neural kind is recorded and a key-less edit of it removes it."""
    _log_stable_select(reg, "ss", "flag", monkeypatch)
    _strip(_rec(reg, "ss"), model_kinds=["stable_select"])
    assert not _formal(reg, "ss"), (_st(reg, "ss"), gates.benchmark_promotion_block(reg, "ss"))


@pytest.mark.xfail(strict=True, reason="R8-1: deleting the record of a stable_select over lstm reads not_applicable (row_neural is computed from the row's model_kind only)")
def test_pin_deleting_the_record_of_a_stable_select_over_lstm_does_not_turn_it_into_formal_evidence(reg, monkeypatch):
    _log_stable_select(reg, "ss", "flag", monkeypatch)
    _rec(reg, "ss").unlink()
    assert not _formal(reg, "ss"), (_st(reg, "ss"), gates.benchmark_promotion_block(reg, "ss"))


@pytest.mark.xfail(strict=True, reason="R8-2: the lineage is in the registry row (parent_id) but a key-less edit of the file makes a child of an unvalidated parent formal")
def test_pin_stripping_the_seal_of_a_derived_child_of_an_unvalidated_parent_keeps_it_unvalidated(reg, monkeypatch):
    """The lineage (`parent_id`) is in the registry row, but the reader only trusts the file: a key-less edit makes a derivation of an unvalidated network read `not_applicable` and formal."""
    _log(reg, "kid", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    _strip(_rec(reg, "kid"))
    assert not _formal(reg, "kid"), (_st(reg, "kid"), gates.benchmark_promotion_block(reg, "kid"))


@pytest.mark.xfail(strict=True, reason="R8-2: deleting the child's record reads not_applicable although the row names an unvalidated parent")
def test_pin_deleting_the_record_of_a_derived_child_of_an_unvalidated_parent_keeps_it_unvalidated(reg, monkeypatch):
    _log(reg, "kid", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    _rec(reg, "kid").unlink()
    assert not _formal(reg, "kid"), (_st(reg, "kid"), gates.benchmark_promotion_block(reg, "kid"))


@pytest.mark.xfail(strict=True, reason="R8-3: status_of_id reads the live row and ignores the sealed tombstone, so delete + re-log of the same id clears the unvalidated trial")
def test_pin_recreating_a_deleted_unvalidated_experiment_id_as_a_clean_one_does_not_unlock_the_selection_tests_of_its_study(reg, monkeypatch):
    """`status_of_id` reads the live row when the id exists and ignores the tombstone, so delete + re-log of the same id replaces the sealed `unvalidated` trial with a clean ridge under the study's trial row."""
    sel = _study_over(monkeypatch, ["lstm_unval"])
    reg.delete_experiment("lstm_unval")
    _log(reg, "lstm_unval", "ridge", "enforce", monkeypatch)
    assert reg.tombstone_status("lstm_unval") == "unvalidated"                                                  # the tombstone still says so
    with pytest.raises(ValueError, match="(?i)unvalidated"):
        sel.evaluate_study(reg, "s", persist_rows=False)


@pytest.mark.xfail(strict=True, reason="R8-12: log_experiment reads the parent with get_experiment, which raises for a deleted parent, and falls back to 'unknown/legacy' (rank 2, not refused) instead of the sealed tombstone status")
def test_pin_a_child_logged_after_its_unvalidated_parent_was_deleted_inherits_the_tombstone_status(reg, monkeypatch):
    reg.delete_experiment("lstm_unval")
    assert reg.tombstone_status("lstm_unval") == "unvalidated"
    _log(reg, "kid", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    assert _st(reg, "kid") == "unvalidated", _st(reg, "kid")
    assert not _formal(reg, "kid")
