"""INDEPENDENT re-verification (round 7) of S14.0.27 vs amended A-001: the sealed status record, the integrity key and the derived-experiment paths attacked again, plus every neural kind of the ML catalogue through the
status -> downstream -> promotion -> registration chain. Controls pass today. Pins are strict xfail: each fails today for the stated reason and must flip by decorator removal only.
Synthetic data only; isolated roots (nothing is written to the repository); no protected holdout; nothing is trained here (experiments are logged with the registry's own log_experiment, as the round-5/6 tests do)."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from src.benchmarks import validation_status as vs
from src.ml import gates, governance as gv, registry as rg
from src.ml.deep import integrity
from src.mllab import gate
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _st, isolated, reg  # noqa: F401


def _rec(r, eid) -> Path:
    return Path(r.get_experiment(eid)["artifact_dir"]) / "benchmark_status.json"


# ------------------------------------------------------------------------------------------------------------------ controls: corrupt / hostile status files fail closed
@pytest.mark.parametrize("name,content", [
    ("truncated", '{"model_kinds": ["lstm"], "neural_k'), ("bom", "\ufeff{}"), ("nul", "\x00"), ("empty", ""), ("array", "[]"), ("null", "null"), ("string", '"benchmark_passed"'),
    ("bigint", '{"validation_status": 1' + "0" * 5000 + "}"), ("hugestr", '{"a":"' + "x" * 20_000_000 + '"}'), ("number", "1"), ("nan", '{"validation_status": NaN}'),
])
def test_control_a_corrupt_or_hostile_status_file_of_a_neural_experiment_reads_unvalidated(reg, name, content):
    _rec(reg, "lstm_rec").write_text(content, encoding="utf-8")
    assert _st(reg, "lstm_rec") == "unvalidated", name
    with pytest.raises(ValueError):
        gates.downstream_benchmark_status(reg, "lstm_rec")
    assert gates.benchmark_promotion_block(reg, "lstm_rec")


def test_control_duplicate_keys_cannot_strengthen_a_sealed_record(reg):
    p = _rec(reg, "lstm_unval")
    raw = p.read_text()
    p.write_text(raw.replace('"validation_status": "unvalidated"', '"validation_status": null, "validation_status": "unvalidated"', 1))          # the seal covers the parsed value
    assert _st(reg, "lstm_unval") == "unvalidated"
    p.write_text(raw.replace('"validation_status": "unvalidated"', '"validation_status": "unvalidated", "validation_status": null', 1))
    assert _st(reg, "lstm_unval") == "unvalidated"                                                                                                  # an edit of a sealed field breaks the seal


def test_control_a_sealed_non_neural_record_replayed_into_a_neural_experiment_fails_closed(reg, monkeypatch):
    _log(reg, "ridge_x", "ridge", "enforce", monkeypatch)
    donor = json.loads(_rec(reg, "ridge_x").read_text())                                   # sealed, not_applicable, for experiment id ridge_x
    _rec(reg, "lstm_unval").write_text(json.dumps(donor))                                  # replayed across kinds AND ids
    assert _st(reg, "lstm_unval") == "unvalidated"


def test_control_a_symlinked_experiment_directory_does_not_borrow_another_experiments_record(reg, tmp_path):
    d = Path(reg.get_experiment("lstm_unval")["artifact_dir"])
    donor = Path(reg.get_experiment("lstm_rec")["artifact_dir"])
    stash = tmp_path / "stash"
    d.rename(stash)
    try:
        d.symlink_to(donor, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    assert _st(reg, "lstm_unval") == "unvalidated"                                         # the record is sealed to lstm_rec, not lstm_unval


def test_control_a_copied_experiment_directory_keeps_its_own_id_binding(reg, tmp_path):
    import shutil

    d = Path(reg.get_experiment("lstm_unval")["artifact_dir"])
    src = Path(reg.get_experiment("lstm_rec")["artifact_dir"])
    shutil.copy(src / "benchmark_status.json", d / "benchmark_status.json")                # copy/rename of an experiment directory's record onto another experiment
    assert _st(reg, "lstm_unval") == "unvalidated"


def test_control_concurrent_writers_never_make_a_neural_record_read_stronger_than_unvalidated(reg):
    p = _rec(reg, "lstm_unval")
    good = p.read_text()
    stop = threading.Event()

    def writer():
        i = 0
        while not stop.is_set():
            p.write_text(good if i % 2 == 0 else good[: len(good) // 2])
            i += 1

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    seen = set()
    try:
        for _ in range(1500):
            seen.add(_st(reg, "lstm_unval"))
    finally:
        stop.set()
        t.join(5)
    assert seen <= {"unvalidated"}, seen


# ------------------------------------------------------------------------------------------------------------------ pins: an exception while reading the record is read as 'legacy', not as unvalidated
def _plant_deep_json(r, eid):
    _rec(r, eid).write_text("[" * 200000)                                                  # a plain file edit, no key: json.loads raises RecursionError (not ValueError/OSError)


def test_pin_a_recursion_error_status_file_does_not_turn_an_unvalidated_experiment_into_legacy(reg):
    _plant_deep_json(reg, "lstm_unval")
    with pytest.raises(ValueError, match="(?i)unvalidated"):
        vs.gate(reg, ["lstm_unval"], False, "r7")


def test_pin_one_corrupt_record_does_not_break_the_leaderboard_for_every_experiment(reg):
    _plant_deep_json(reg, "lstm_unval")
    rows = reg.leaderboard()
    assert {r["id"] for r in rows} >= {"lstm_rec", "lstm_unval"}
    assert [r for r in rows if r["id"] == "lstm_unval"][0].get("validation_status") == "unvalidated"


def test_pin_the_promotion_block_returns_a_refusal_for_an_unreadable_record(reg):
    _plant_deep_json(reg, "lstm_unval")
    msg = gates.benchmark_promotion_block(reg, "lstm_unval")
    assert msg and "lstm" in msg


# ------------------------------------------------------------------------------------------------------------------ every neural kind of the catalogue through the chain
def _catalogue_neural_kinds():
    from src.ml import models

    return [m["kind"] for m in models.model_catalog() if m["kind"] in gate.neural_kinds()]


def test_control_every_catalogue_model_that_is_neural_is_in_the_gate_inventory():
    from src.ml import models

    neural_families = {"deep sequence", "forecasting", "representation", "graph", "reinforcement"}
    fam = {m["kind"]: m["family"] for m in models.model_catalog()}
    missing = sorted(k for k, f in fam.items() if f in neural_families and k not in gate.neural_kinds())
    assert missing == [], missing


@pytest.mark.parametrize("kind", _catalogue_neural_kinds())
def test_control_a_neural_kind_logged_opted_down_is_unvalidated_refused_downstream_not_promotable_and_not_registrable(reg, monkeypatch, kind):
    eid = f"k_{kind}"
    _log(reg, eid, kind, "flag", monkeypatch)
    assert _st(reg, eid) == "unvalidated"
    with pytest.raises(ValueError):
        gates.downstream_benchmark_status(reg, eid)
    msg = gates.benchmark_promotion_block(reg, eid)
    assert msg and kind in msg, msg
    monkeypatch.setattr(gv, "identity", lambda registry, e, lh=None: {"schema": "x", "experiment_id": e, "settings": {}})
    with pytest.raises(Exception, match="(?i)unvalidated"):
        gv.register_version(reg, eid, actor="t")                                           # no acknowledgement: refused


@pytest.mark.parametrize("kind", _catalogue_neural_kinds())
def test_control_a_neural_kind_logged_under_enforce_is_a_ladder_record_never_promotable(reg, monkeypatch, kind):
    eid = f"e_{kind}"
    _log(reg, eid, kind, "enforce", monkeypatch)
    assert _st(reg, eid) == "benchmark_recorded"
    assert gates.benchmark_promotion_block(reg, eid)                                       # a ladder RECORD is not acceptance evidence for the network


def test_control_derived_experiments_of_every_neural_kind_keep_the_weakest_status(reg, monkeypatch):
    for kind in _catalogue_neural_kinds():
        _log(reg, f"p_{kind}", kind, "flag", monkeypatch)
        for i, child_kind in enumerate(("ridge", "model_ensemble", "stable_select")):
            _log(reg, f"c_{kind}_{i}", child_kind, "enforce", monkeypatch, parent_id=f"p_{kind}")
            assert _st(reg, f"c_{kind}_{i}") == "unvalidated", (kind, child_kind)


def test_control_a_stable_select_or_ensemble_naming_a_neural_member_in_any_supported_spelling_is_a_neural_spec():
    for spec in ({"kind": "model_ensemble", "params": {"members": "ridge,lstm"}}, {"kind": "model_ensemble", "params": {"members": ["ridge", " gru "]}},
                 {"kind": "stable_select", "params": {"base": "lstm"}}, {"kind": "ridge", "params": {"estimator": {"kind": "tcn"}}}):
        assert gate.neural_in(gate.model_kinds(spec)), spec


# ------------------------------------------------------------------------------------------------------------------ the integrity key
@pytest.fixture()
def keyfile(tmp_path, monkeypatch):
    monkeypatch.delenv(integrity.ENV, raising=False)
    p = tmp_path / "user" / ".integrity_key"
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.setattr(integrity, "_cache", {})
    monkeypatch.setattr(integrity, "_volatile", set())
    return p


def test_control_a_fresh_key_is_32_random_bytes_with_owner_only_permissions(keyfile):
    k = integrity.durable_key()
    assert len(k) == 32 and keyfile.is_file()
    if os.name == "posix":
        assert (keyfile.stat().st_mode & 0o077) == 0


def test_control_an_unwritable_key_location_yields_no_durable_key_and_no_seal(keyfile, tmp_path, monkeypatch):
    blocker = tmp_path / "blocked"
    blocker.write_text("a file where the directory should be")
    monkeypatch.setattr(integrity, "key_path", lambda: blocker / ".integrity_key")
    with pytest.raises(integrity.KeyUnavailable):
        integrity.durable_key()
    r = rg.Registry(tmp_path / "reg2")
    _log(r, "lstm_nokey", "lstm", "enforce", monkeypatch)
    assert "seal" not in json.loads(_rec(r, "lstm_nokey").read_text()) and _st(r, "lstm_nokey") == "unvalidated"


def test_control_a_non_hex_key_file_gives_no_durable_key(keyfile):
    keyfile.parent.mkdir(parents=True)
    keyfile.write_text("not hex at all")
    with pytest.raises(integrity.KeyUnavailable):
        integrity.durable_key()


def test_pin_an_empty_key_file_is_not_a_durable_key_and_cannot_be_used_to_forge_a_seal(keyfile, tmp_path, monkeypatch):
    import hashlib
    import hmac

    keyfile.parent.mkdir(parents=True)
    keyfile.write_text("")                                                                  # truncated key file
    r = rg.Registry(tmp_path / "reg3")
    _log(r, "lstm_u", "lstm", "flag", monkeypatch)
    rec = json.loads(_rec(r, "lstm_u").read_text())
    forged = {**rec, "validation_status": None, "gate_mode": "enforce"}
    body = {"experiment": "lstm_u", **{k: forged.get(k) for k in rg.SEAL_FIELDS}}
    forged["seal"] = hmac.new(b"", json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode(), hashlib.sha256).hexdigest()      # computed WITHOUT any secret
    _rec(r, "lstm_u").write_text(json.dumps(forged))
    assert _st(r, "lstm_u") == "unvalidated"


def test_pin_a_blank_or_trivially_short_operator_key_is_refused(keyfile, monkeypatch):
    for bad in (" ", "\t", "0", "a"):
        monkeypatch.setenv(integrity.ENV, bad)
        monkeypatch.setattr(integrity, "_cache", {})
        with pytest.raises(integrity.KeyUnavailable):
            integrity.durable_key()


def test_control_changing_the_key_invalidates_old_seals_fail_closed(keyfile, tmp_path, monkeypatch):
    r = rg.Registry(tmp_path / "reg4")
    _log(r, "lstm_k", "lstm", "enforce", monkeypatch)
    assert _st(r, "lstm_k") == "benchmark_recorded"
    monkeypatch.setenv(integrity.ENV, "ab" * 32)                                            # a rotated key
    assert _st(r, "lstm_k") == "unvalidated"                                                # old seals do not verify: neural experiments fall to unvalidated until re-sealed by an operator


# ------------------------------------------------------------------------------------------------------------------ deleting an unvalidated experiment launders the selection evidence of its study
def _study_over(monkeypatch, members):
    import pandas as pd
    from src.ml import research_controls as rc, selection as sel

    monkeypatch.setattr(rc, "study_family", lambda registry, sid: [sid])
    monkeypatch.setattr(rc, "_latest", lambda registry, ids: [{"op_key": f"op{i}", "experiment_id": m, "counts": True, "study_id": "s", "state": "done", "kind": "model_choice"} for i, m in enumerate(members)])
    monkeypatch.setattr(sel, "trial_matrix", lambda registry, sid: (pd.DataFrame(), len(members), ["no streams"]))
    return sel


def test_control_selection_tests_over_a_study_with_a_live_unvalidated_trial_are_refused(reg, monkeypatch):
    sel = _study_over(monkeypatch, ["lstm_unval"])
    with pytest.raises(ValueError, match="UNVALIDATED"):
        sel.evaluate_study(reg, "s", persist_rows=False)


def test_pin_deleting_an_unvalidated_experiment_does_not_unlock_selection_tests_over_its_study(reg, monkeypatch):
    sel = _study_over(monkeypatch, ["lstm_unval"])
    reg.delete_experiment("lstm_unval")
    out = None
    try:
        out = sel.evaluate_study(reg, "s", persist_rows=False)
    except ValueError as exc:
        assert "unvalidated" in str(exc).lower()
        return
    assert out["exploratory"] is True and out["validation_status"] == "unvalidated", (out["validation_status"], out["exploratory"])
