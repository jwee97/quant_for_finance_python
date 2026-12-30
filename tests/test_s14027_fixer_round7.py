"""S14.0.27 (A-001), round 7 fixer tests (synthetic, isolated roots, nothing trained): hostile status files never raise and read unvalidated, deleted experiments keep their status, short or blank integrity keys are not keys,
the stronger route scan, ops promotion classification, label stickiness, the research evidence label."""
from __future__ import annotations

import functools
import json
from pathlib import Path

import pytest

from src.benchmarks import validation_status as vs
from src.ml import gates, registry as rg
from src.ml.deep import integrity
from src.webapp import status_scan as ss
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _st, isolated, reg  # noqa: F401


def _p(r, eid) -> Path:
    return Path(r.get_experiment(eid)["artifact_dir"]) / "benchmark_status.json"


# ------------------------------------------------------------------------------------------------------------------ R7-1/2/3: the ONE reader never raises and fails closed
HOSTILE = {"deep_array": "[" * 200000, "deep_object": '{"a":' * 5000 + "1" + "}" * 5000, "deep_but_small": "[" * 100 + "]" * 100, "huge": '{"a":"' + "x" * 300_000 + '"}', "binary": None, "empty": "", "nan": '{"validation_status": NaN}'}


@pytest.mark.parametrize("name", list(HOSTILE))
def test_a_hostile_status_file_reads_unvalidated_for_every_consumer_and_never_raises(reg, name):
    raw = HOSTILE[name]
    if raw is None:
        _p(reg, "lstm_rec").write_bytes(b"\xff\xfe\x00\x80binary")
    else:
        _p(reg, "lstm_rec").write_text(raw)
    assert _st(reg, "lstm_rec") == "unvalidated"
    assert vs.statuses_of(reg, ["lstm_rec", "lstm_unval"]) == {"lstm_rec": "unvalidated", "lstm_unval": "unvalidated"}
    rows = {r["id"]: r for r in reg.leaderboard()}
    assert rows["lstm_rec"]["validation_status"] == "unvalidated" and "lstm_unval" in rows
    assert "lstm" in gates.benchmark_promotion_block(reg, "lstm_rec")
    with pytest.raises(ValueError, match="(?i)unvalidated"):
        gates.downstream_benchmark_status(reg, "lstm_rec")
    with pytest.raises(ValueError, match="(?i)unvalidated"):
        vs.gate(reg, ["lstm_rec"], False, "r7")


def test_read_status_record_bounds_size_and_nesting_before_parsing(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("[" * 65 + "]" * 65)
    assert rg.read_status_record(p) is None
    p.write_text('{"a": ' + "[" * 10 + "]" * 10 + "}")
    assert rg.read_status_record(p) == {"a": [[[[[[[[[[]]]]]]]]]]}
    p.write_text('{"s": "[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[["}')
    assert rg.read_status_record(p) is not None                                                      # brackets inside a string are not nesting
    assert rg.read_status_record(tmp_path / "missing.json") is None


def test_a_hostile_record_of_a_non_neural_experiment_also_reads_unvalidated(reg, monkeypatch):
    _log(reg, "lin", "ridge", "enforce", monkeypatch)
    _p(reg, "lin").write_text("[" * 200000)
    assert _st(reg, "lin") == "unvalidated"                                                          # an unreadable record is never read as clean


# ------------------------------------------------------------------------------------------------------------------ R7-9: a deleted experiment keeps its status
def test_a_deleted_experiment_keeps_its_status_in_a_sealed_tombstone(reg, monkeypatch):
    _log(reg, "ridge_gone", "ridge", "enforce", monkeypatch)
    reg.delete_experiment("lstm_unval")
    reg.delete_experiment("lstm_rec")
    reg.delete_experiment("ridge_gone")
    assert [reg.tombstone_status(i) for i in ("lstm_unval", "lstm_rec", "ridge_gone", "never_existed")] == ["unvalidated", "benchmark_recorded", "not_applicable", None]
    assert vs.statuses_of(reg, ["lstm_unval", "lstm_rec", "never_existed"]) == {"lstm_unval": "unvalidated", "lstm_rec": "benchmark_recorded", "never_existed": "unknown/legacy"}


def test_a_forged_or_missing_tombstone_status_reads_unvalidated(reg):
    reg.delete_experiment("lstm_rec")
    with reg._conn() as c:                                                                           # noqa: SLF001
        c.execute("UPDATE tombstone_status SET validation_status='not_applicable' WHERE experiment_id='lstm_rec'")
    assert reg.tombstone_status("lstm_rec") == "unvalidated"                                         # the seal binds the status
    with reg._conn() as c:                                                                           # noqa: SLF001
        c.execute("DELETE FROM tombstone_status WHERE experiment_id='lstm_rec'")
    assert reg.tombstone_status("lstm_rec") == "unvalidated"                                         # a tombstone from before this record: unknown reads unvalidated


def test_selection_over_a_study_whose_unvalidated_trial_was_deleted_is_still_refused(reg, monkeypatch):
    from tests.test_s14027_fixer_round6 import _fake_study

    sel = _fake_study(monkeypatch, ["lstm_unval"])
    with pytest.raises(ValueError, match="UNVALIDATED"):
        sel.evaluate_study(reg, "s", persist_rows=False)
    reg.delete_experiment("lstm_unval")
    with pytest.raises(ValueError, match="UNVALIDATED"):
        sel.evaluate_study(reg, "s", persist_rows=False)
    out = sel.evaluate_study(reg, "s", persist_rows=False, acknowledge_unvalidated=True)
    assert out["exploratory"] is True and out["validation_status"] == "unvalidated"


def test_a_deleted_validated_trial_keeps_its_own_weaker_label(reg, monkeypatch):
    from tests.test_s14027_fixer_round6 import _fake_study

    sel = _fake_study(monkeypatch, ["lstm_rec"])
    reg.delete_experiment("lstm_rec")
    out = sel.evaluate_study(reg, "s", persist_rows=False)
    assert out["validation_status"] == "benchmark_recorded" and out["exploratory"] is False


def test_the_delete_route_reason_states_the_tombstone_status():
    from src.webapp import status_policy as sp

    rule, why = sp.ROUTES[("POST", "/api/ml/delete")]
    assert rule == "exempt" and "tombstone" in why and "status" in why


# ------------------------------------------------------------------------------------------------------------------ R7-K1/K2: the integrity key
@pytest.fixture()
def keyfile(tmp_path, monkeypatch):
    monkeypatch.delenv(integrity.ENV, raising=False)
    p = tmp_path / "user" / ".integrity_key"
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.setattr(integrity, "_cache", {})
    monkeypatch.setattr(integrity, "_volatile", set())
    return p


@pytest.mark.parametrize("content", ["", " ", "\n", "0", "a", "ab" * 7, "short key", "zz"])
def test_a_blank_or_short_key_file_is_not_a_durable_key(keyfile, content):
    keyfile.parent.mkdir(parents=True)
    keyfile.write_text(content)
    with pytest.raises(integrity.KeyUnavailable):
        integrity.durable_key()
    assert len(integrity.key()) == 32 and integrity.key() != b""                                      # checkpoints still get a (volatile) key; it is never the empty key


@pytest.mark.parametrize("value", [" ", "\t", "0", "a", "short", "ab" * 7, "ab" * 16, "ab" * 32, "00" * 32, "x" * 40])                     # short, or 32+ bytes of a trivial repetition
def test_a_blank_or_short_operator_key_is_refused(keyfile, monkeypatch, value):
    monkeypatch.setenv(integrity.ENV, value)
    with pytest.raises(integrity.KeyUnavailable):
        integrity.durable_key()
    assert integrity.key() != b""


@pytest.mark.parametrize("value", ["00112233445566778899aabbccddeeff" * 2, "a long operator passphrase of enough characters"])
def test_an_adequate_operator_key_is_durable(keyfile, monkeypatch, value):
    monkeypatch.setenv(integrity.ENV, value)
    assert len(integrity.durable_key()) >= 32


def test_a_seal_made_with_the_empty_key_does_not_verify(keyfile, tmp_path, monkeypatch):
    import hashlib
    import hmac

    keyfile.parent.mkdir(parents=True)
    keyfile.write_text("")
    r = rg.Registry(tmp_path / "rr")
    _log(r, "lstm_u", "lstm", "flag", monkeypatch)
    rec = json.loads(_p(r, "lstm_u").read_text())
    forged = {**rec, "validation_status": None, "gate_mode": "enforce"}
    body = {"experiment": "lstm_u", **{k: forged.get(k) for k in rg.SEAL_FIELDS}}
    forged["seal"] = hmac.new(b"", json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode(), hashlib.sha256).hexdigest()
    _p(r, "lstm_u").write_text(json.dumps(forged))
    assert _st(r, "lstm_u") == "unvalidated"


def test_a_fresh_key_file_is_still_created_and_adequate(keyfile):
    assert len(integrity.durable_key()) == 32 and keyfile.is_file()


# ------------------------------------------------------------------------------------------------------------------ R7-G: the scan
class _Reg:
    def get_experiment(self, i):
        return {}

    def forward_signals(self, i):
        return []


REGISTRY = _Reg()


def test_the_reader_set_is_derived_from_the_registry_class_by_ast():
    names = ss.registry_reader_names()
    assert {"get_experiment", "report", "experiment_dir", "forward_signals", "leaderboard", "list_experiments"} <= names
    assert not any("status" in n or "tomb" in n for n in names)                                      # consulting a status is not reading the experiment


def test_a_new_registry_method_taking_an_experiment_id_is_a_reader_without_editing_any_list(tmp_path, monkeypatch):
    src = (Path(ss.REGISTRY_SOURCE)).read_text().replace("    def delete_experiment(self, exp_id: str) -> None:", "    def brand_new_reader(self, exp_id: str):\n        return 1\n\n    def delete_experiment(self, exp_id: str) -> None:", 1)
    fake = tmp_path / "registry.py"
    fake.write_text(src)
    monkeypatch.setattr(ss, "REGISTRY_SOURCE", fake)
    assert "brand_new_reader" in ss.registry_reader_names()


def test_the_scan_sees_partial_with_arguments_getattr_literals_and_chained_aliases():
    def inner(body):
        return REGISTRY.get_experiment(body["id"])

    assert ss.reaches_experiment_store(functools.partial(inner, {}))
    assert ss.reaches_experiment_store(lambda body: getattr(REGISTRY, "forward_" + "signals")(body["id"]))
    assert ss.reaches_experiment_store(lambda body: getattr(REGISTRY, body["name"])(body["id"]))       # a computed attribute NAME on a Registry: unknown, fail closed

    def aliased(body):
        reg_ = REGISTRY
        f = reg_.forward_signals
        return f(body["id"])

    assert ss.reaches_experiment_store(aliased)


def test_the_scan_does_not_flag_unrelated_handlers():
    class Other:
        def report(self):
            return 1

    o = Other()
    assert not ss.reaches_experiment_store(lambda body: o.report())
    assert not ss.reaches_experiment_store(functools.partial(print, "x"))


def test_a_handler_whose_repository_source_is_unreadable_fails_closed():
    ns: dict = {"__name__": "src.fake_module"}
    exec("def handler(body):\n    return 1\n", ns)                                                    # noqa: S102  no source file: inspect cannot read it
    assert ss.reaches_experiment_store(ns["handler"])


# ------------------------------------------------------------------------------------------------------------------ R7-O1/O2: ops promotion classification
def _ops(tmp_path):
    from src.ops.store import ModelRegistry

    return ModelRegistry(tmp_path / "ops")


@pytest.mark.parametrize("spec", [
    {"model": {"kind": "LSTM"}}, {"model": {"kind": " lstm "}}, {"model_kind": "gru"}, {"estimator": {"kind": "TCN"}}, {"net": "lstm"}, {"type": "Recurrent-PPO"}, {"family": "lstm"}, {"algo": "patchtst"},
    {"model": "somenewnet"}, {"members": "ridge, lstm"}, {"layers": [{"model": "GRU"}]}, {"params": {"architecture": "N_BEATS"}}, {"name": "Deep_Window"}])
def test_every_spelling_of_a_neural_or_unknown_model_is_not_promotable_without_a_benchmark_record(tmp_path, spec):
    r = _ops(tmp_path)
    v = r.register("m", params=spec, metrics={})
    assert r.promotion_check("m", v)[0] is False


@pytest.mark.parametrize("spec", [{"kind": "ridge"}, {"model": {"kind": "ridge", "params": {"alpha": 1.0}}}, {"model": "lasso"}, {"x": 1}, {"name": "momentum"}])
def test_known_non_neural_specs_stay_promotable(tmp_path, spec):
    r = _ops(tmp_path)
    v = r.register("m", params=spec, metrics={})
    assert r.promotion_check("m", v)[0] is True


# ------------------------------------------------------------------------------------------------------------------ labels
def test_the_research_export_evidence_row_names_unvalidated_beside_walk_forward():
    from src.research import compare as cp

    art = {"id": "a", "evidence": "walk_forward", "refs": {"validation_status": "unvalidated"}}
    text = cp.EVIDENCE_TEXT["walk_forward"] + (", UNVALIDATED" if art["refs"]["validation_status"] == "unvalidated" else "")
    assert text == "walk-forward (out-of-sample), UNVALIDATED"
    src = Path(cp.__file__).read_text()
    assert src.count('", UNVALIDATED"') >= 2                                                         # both the assumptions row and the export's evidence_text


def test_an_acknowledged_comparison_label_sticks_to_the_selection_and_survives_serialisation(reg, monkeypatch):
    from src.ml import allocator_compare as alc, experiments as xp

    fake = {"selected": {"allocator": "erc"}, "rows": [], "_series": object()}
    monkeypatch.setattr(xp, "load_run", lambda registry, exp_id: ({"signal": {}, "backtest": {}}, type("D", (), {"horizon": 5})(), type("T", (), {"scores_wide": lambda s, d: None})(), None))
    monkeypatch.setattr(xp, "_compare_core", lambda *a, **k: dict(fake))
    out = xp.compare_saved(reg, "lstm_unval", acknowledge_unvalidated=True)
    assert out["validation_status"] == "unvalidated" and out["exploratory"] is True
    assert out["selected"]["validation_status"] == "unvalidated" and out["selected"]["exploratory"] is True
    pub = json.loads(json.dumps(alc.public(out), default=str))
    assert pub["selected"]["exploratory"] is True and pub["validation_status"] == "unvalidated"
    clean = xp.compare_saved(reg, "lstm_rec")
    assert clean["exploratory"] is False and clean["validation_status"] == "benchmark_recorded"
    with pytest.raises(ValueError, match="UNVALIDATED"):
        xp.compare_saved(reg, "lstm_unval")
