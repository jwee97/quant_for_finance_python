"""S14.0.27 round 9 fixer: kind spellings in log_experiment, the documented lineage depth bound, and the sealed-tombstone derivation (R9-1) with and without a durable key."""
import pytest

from src.ml.deep import integrity
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _st, isolated, reg  # noqa: F401
from tests.test_verify_s14027_r7_status_integrity import keyfile  # noqa: F401


@pytest.mark.parametrize("kind", ["LSTM ", " lstm", "Lstm", "LSTM\t", "recurrent-ppo", "Recurrent_PPO"])
def test_a_neural_kind_logged_with_padding_or_case_reads_as_neural_not_applicable_never(reg, monkeypatch, kind):
    _log(reg, "k", kind, "flag", monkeypatch)
    assert _st(reg, "k") == "unvalidated"


def test_a_clean_chain_within_the_depth_bound_stays_clean_and_a_deeper_one_fails_closed_documented(reg, monkeypatch):
    prev = None
    for i in range(14):
        _log(reg, f"n{i}", "ridge", "enforce", monkeypatch, parent_id=prev)
        prev = f"n{i}"
    assert _st(reg, "n13") == "not_applicable"
    for i in range(14, 22):
        _log(reg, f"n{i}", "ridge", "enforce", monkeypatch, parent_id=prev)
        prev = f"n{i}"
    assert _st(reg, "n21") == "unvalidated"                                                      # genuinely deep (> 16): fail closed, documented in KNOWN_LIMITATIONS


@pytest.mark.parametrize("durable", [True, False])
def test_the_existence_row_is_not_what_decides_that_an_id_was_deleted(reg, monkeypatch, durable, keyfile):  # noqa: F811
    if not durable:
        monkeypatch.setenv(integrity.ENV, "short")
    reg.delete_experiment("lstm_unval")
    with reg._conn() as c:                                                                            # noqa: SLF001 - database write, no key
        c.execute("DELETE FROM experiment_tombstones WHERE experiment_id='lstm_unval'")
    assert reg.tombstone_status("lstm_unval") == "unvalidated"
    _log(reg, "kid", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    assert _st(reg, "kid") == "unvalidated"
    _log(reg, "lstm_unval", "ridge", "enforce", monkeypatch)
    assert _st(reg, "lstm_unval") == "unvalidated"


def test_a_surviving_sealed_fact_of_an_id_with_no_live_row_is_a_deletion_even_with_every_tombstone_row_gone(reg):
    reg.delete_experiment("lstm_unval")
    with reg._conn() as c:                                                                            # noqa: SLF001
        c.execute("DELETE FROM experiment_tombstones WHERE experiment_id='lstm_unval'")
        c.execute("DELETE FROM tombstone_status WHERE experiment_id='lstm_unval'")
    assert reg.tombstone_status("lstm_unval") == "unvalidated"                                        # the sealed status_facts row survives and says unvalidated
