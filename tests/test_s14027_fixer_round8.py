"""S14.0.27 round 8 fixer: further adversarial tests of the registry-derived status (neural-ness, lineage, tombstone) beyond the verifier's pins, and the scan shapes."""
import json

import pytest

from src.benchmarks import validation_status as vs
from src.ml import registry as rg
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _st, isolated, reg  # noqa: F401
from tests.test_verify_s14027_r7_status_integrity import _rec  # noqa: F401
from tests.test_verify_s14027_r8_status import _log_stable_select, _strip


def test_a_forged_or_deleted_facts_row_cannot_clear_a_stable_select_over_lstm(reg, monkeypatch):
    _log_stable_select(reg, "ss", "flag", monkeypatch)
    _strip(_rec(reg, "ss"), model_kinds=["stable_select"])
    with reg._conn() as c:                                                                                   # noqa: SLF001 - database write access, no key
        c.execute(f"UPDATE {rg.FACTS_TABLE} SET neural_kinds='[]', validation_status=NULL WHERE experiment_id='ss'")
    assert _st(reg, "ss") == "unvalidated"
    with reg._conn() as c:                                                                                   # noqa: SLF001
        c.execute(f"DELETE FROM {rg.FACTS_TABLE} WHERE experiment_id='ss'")
    assert _st(reg, "ss") == "unvalidated"                                                                    # a composite kind no sealed facts vouch for is assumed to hold a network


def test_a_stable_select_over_ridge_stays_not_applicable_and_is_not_over_blocked(reg, monkeypatch):
    monkeypatch.setenv(ENV, "enforce")
    cfg = {"name": "sr", "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": "stable_select", "params": {"base": "ridge"}}, "signal": {"method": "rank"}}
    reg.log_experiment("sr", cfg, "hsr", "k", 0)
    assert _st(reg, "sr") == "not_applicable"


def test_a_lineage_cycle_and_a_very_deep_chain_fail_closed_without_raising(reg, monkeypatch):
    _log(reg, "a", "ridge", "enforce", monkeypatch, parent_id="b")
    _log(reg, "b", "ridge", "enforce", monkeypatch, parent_id="a")
    assert _st(reg, "a") != "benchmark_passed"                                                                 # no exception; a cycle reads as the weakest it can
    prev = "lstm_unval"
    for i in range(20):
        _log(reg, f"c{i}", "ridge", "enforce", monkeypatch, parent_id=prev)
        prev = f"c{i}"
    assert _st(reg, "c19") == "unvalidated"


def test_a_tombstoned_id_stays_unvalidated_after_it_is_deleted_again_and_re_logged(reg, monkeypatch):
    reg.delete_experiment("lstm_unval")
    _log(reg, "lstm_unval", "ridge", "enforce", monkeypatch)
    assert _st(reg, "lstm_unval") == "unvalidated"
    reg.delete_experiment("lstm_unval")
    _log(reg, "lstm_unval", "ridge", "enforce", monkeypatch)
    assert _st(reg, "lstm_unval") == "unvalidated" and reg.tombstone_status("lstm_unval") == "unvalidated"


def test_a_grandchild_of_a_deleted_unvalidated_grandparent_inherits_through_the_tombstone(reg, monkeypatch):
    _log(reg, "kid", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    reg.delete_experiment("lstm_unval")
    _log(reg, "grandkid", "ridge", "enforce", monkeypatch, parent_id="kid")
    _rec(reg, "kid").unlink()
    _rec(reg, "grandkid").unlink()
    assert _st(reg, "kid") == "unvalidated" and _st(reg, "grandkid") == "unvalidated"


def test_the_scan_follows_a_property_and_a_local_import_and_a_folded_file_name_together():
    import tests.test_verify_s14027_r8_scan as t
    assert t.scan(t._lazy_plain) and t.scan(t._concat_filename) and t.scan(t._Facade().handler) and t.scan(t._methodcaller)
