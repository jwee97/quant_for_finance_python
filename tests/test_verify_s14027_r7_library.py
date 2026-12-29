"""INDEPENDENT re-verification (round 7) of S14.0.27 vs amended A-001, library layer over a REAL one-epoch LSTM trained under the flag gate on a synthetic panel (tests.ml_helpers.make_bundle, no network, no protected data): the round-6 library
refusals (diagnostics.run / multiseed, compare_saved, calibration_saved, selection.evaluate_study, ForwardTracker) attacked with hostile acknowledgement values, the labels they attach, the stored records, and the derived-experiment
paths (copy / rename of the experiment, replayed status, retrained claim). Controls pass today. Synthetic data only; isolated roots."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.ml import diagnostics as dx, experiments as xp, gates, registry as rg
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _st, isolated, reg, trained  # noqa: F401

HOSTILE = ["true", "True", 1, 1.0, [True], {"v": True}, "yes", 2, -1, [[True]], "", None, 0]


def _calls(r, lid):
    return {
        "diagnostics.run": lambda **k: dx.run(r, lid, actor="r7", n_boot=50, seed=0, **k),
        "diagnostics.multiseed": lambda **k: dx.multiseed(r, lid, [1, 2], **k),
        "compare_saved": lambda **k: xp.compare_saved(r, lid, **k),
        "calibration_saved": lambda **k: xp.calibration_saved(r, lid, {}, **k),
    }


@pytest.mark.parametrize("name", ["diagnostics.run", "diagnostics.multiseed", "compare_saved", "calibration_saved"])
def test_control_no_hostile_acknowledge_value_unlocks_a_library_refusal(trained, name):
    r, lid, _ = trained
    assert _st(r, lid) == "unvalidated"
    call = _calls(r, lid)[name]
    for v in HOSTILE:
        with pytest.raises(Exception, match="(?i)unvalidated"):
            call(acknowledge_unvalidated=v)


def test_control_the_default_call_refuses_and_nothing_is_stored(trained):
    r, lid, _ = trained
    before = sorted(p.name for p in Path(r.get_experiment(lid)["artifact_dir"]).iterdir())
    with pytest.raises(ValueError, match="(?i)unvalidated"):
        dx.run(r, lid, actor="r7", n_boot=50, seed=0)
    assert sorted(p.name for p in Path(r.get_experiment(lid)["artifact_dir"]).iterdir()) == before


def test_control_an_acknowledged_diagnostics_run_is_labelled_exploratory_in_the_reply_and_the_stored_record(trained):
    r, lid, _ = trained
    out = dx.run(r, lid, actor="r7", n_boot=50, seed=0, acknowledge_unvalidated=True)
    s = json.dumps(out, default=str).lower()
    assert "unvalidated" in s and "exploratory" in s, s[:300]
    with r._conn() as c:                                                                       # noqa: SLF001  the stored analysis record itself
        rows = [row["content"] for row in c.execute("SELECT content FROM analysis_records WHERE subject_id=?", (lid,)).fetchall()]
    assert rows, "the acknowledged run stores its record"
    stored = " ".join(rows).lower()
    assert "unvalidated" in stored and "exploratory" in stored


def test_control_an_acknowledged_compare_and_calibration_are_labelled(trained):
    r, lid, _ = trained
    for name in ("compare_saved", "calibration_saved"):
        try:
            out = _calls(r, lid)[name](acknowledge_unvalidated=True)
        except Exception as exc:                                                              # a data / settings error AFTER the status gate is not a refusal of the status
            assert "nvalidated" not in str(exc), (name, str(exc)[:200])
            continue
        s = json.dumps(out, default=str).lower()
        assert "unvalidated" in s and "exploratory" in s, (name, s[:300])


# ------------------------------------------------------------------------------------------------------------------ derived experiments of a REAL unvalidated run
def test_control_a_bare_retrained_claim_without_any_evidence_inherits_the_status(reg, monkeypatch):
    _log(reg, "claim", "ridge", "enforce", monkeypatch, parent_id="lstm_unval", retrained=True)
    assert _st(reg, "claim") == "unvalidated"                                                  # the retired round-5 test's first assertion, kept alive here


def test_control_a_renamed_copy_of_the_real_experiment_directory_does_not_acquire_another_status(trained, tmp_path):
    r, lid, _ = trained
    d = Path(r.get_experiment(lid)["artifact_dir"])
    copy = tmp_path / "copy_of_run"
    shutil.copytree(d, copy)
    row = {**r.get_experiment(lid), "id": "renamed_copy", "artifact_dir": str(copy)}
    assert r.benchmark_status_of(row) == "unvalidated"                                         # the seal binds the experiment id: a copy under another id reads unvalidated


def test_control_a_real_unvalidated_run_is_not_promotable_registrable_or_forward_trackable(trained, monkeypatch):
    from src.ml import governance as gv
    from src.ml.monitoring import ForwardTracker

    r, lid, _ = trained
    assert gates.benchmark_promotion_block(r, lid)
    monkeypatch.setattr(gv, "identity", lambda registry, eid, lh=None: {"schema": "x", "experiment_id": eid, "settings": {}})
    with pytest.raises(Exception, match="(?i)unvalidated"):
        gv.register_version(r, lid, actor="t")
    t = object.__new__(ForwardTracker)
    t.registry, t.id, t._version, t.acknowledge_unvalidated = r, lid, None, "true"
    with pytest.raises(Exception, match="(?i)unvalidated"):
        t._ledger_version()
