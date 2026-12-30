"""Temporal round 6 (P25.06.01): explicit status of an untiered policy-gated node, transitive untiered lineage, trivial seal keys.

Replaces the cases listed in tests/retired_temporal5.txt WITHOUT editing their assertions: the unedited test bodies of tests/test_verify_phase2_temporal5_verdict.py run here over a LEGACY unclaimed
claim-bearing producer (an ungated claim-bearing node with no tier), because a gated node can no longer be left unclaimed. Synthetic data only."""
from __future__ import annotations

import pytest

from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment.verdict import EnvironmentRestrictions, VerdictSealError, judge, judge_benchmarked, seal_verdict, verify_verdict_seal
from src.ml.deep import integrity
from tests import test_verify_phase2_temporal5_verdict as t5
from tests.phase2_v3_helpers import ENF, FLAG, PERM
from tests.test_verify_phase2_temporal_v3_manifest import KW, canon, chain, rec  # noqa: F401  (rec is a fixture)

VARIED = "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41"


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.delenv("QUANT_ALLOW_TRIVIAL_SEAL_KEY", raising=False)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()


def legacy_untiered(env=ENF, node="fc"):
    """A legacy unclaimed claim-bearing artifact: an ungated claim-bearing node judged with no tier."""
    v, a = judge(node, "portfolio.construct", [], t5.h("a"), None, env=env)
    assert not v.refused and v.final_verdict == "run_unclaimed" and a.label.tier == "unclaimed" and a.label.role == "claim_bearing_artifact"
    assert inh.UNTIERED_FLAG in a.label.data_flags
    return a


# ------------------------------------------------------------------------------------------------ T5-V1
@pytest.mark.parametrize("env", [ENF, PERM, FLAG], ids=["enforce", "unset", "flag"])
def test_a_gated_trainer_without_a_tier_gets_the_explicit_exploratory_status_or_a_refusal(env):
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], t5.h("a"), None, env=env)
    v2, a2 = judge_benchmarked("fc", "forecast.ml_neural", [], t5.h("a"), "exploratory", env=env)
    assert v.final_verdict == v2.final_verdict and v.final_verdict in ("refused", "run_exploratory")
    assert v.final_verdict != "run_unclaimed" and v.seal is None
    assert any("explicit exploratory status" in r for r in v.reasons)
    if a is not None:
        assert a.label.tier == "exploratory" and a.label.claim_bearing and "fc" in a.label.taint and a2.label == a.label
    else:
        assert v.refused


def test_the_operator_floor_refuses_the_implicit_exploratory_status():
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], t5.h("a"), None, env=ENF)
    assert v.refused and a is None
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], t5.h("a"), None, env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory"


@pytest.mark.parametrize("env", [ENF, PERM, FLAG], ids=["enforce", "unset", "flag"])
def test_an_implicitly_exploratory_trainer_never_feeds_a_formal_consumer(env):
    _, fc = judge_benchmarked("fc", "forecast.ml_neural", [], t5.h("a"), None, env=PERM)
    v, a = judge("pf", "portfolio.construct", [fc], t5.h("d"), "formal", env=env)
    assert v.refused and a is None and v.seal is None


def test_a_gated_trainer_with_a_formal_request_is_unchanged_and_needs_a_record():
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], t5.h("a"), "formal", env=ENF)
    assert v.refused and a is None


def test_a_claim_bearing_node_without_a_gate_is_still_unclaimed_and_flagged():
    a = legacy_untiered()
    assert inh.UNTIERED_FLAG in a.label.data_flags


# ------------------------------------------------------------------------------------------------ T5-V2 (the unedited verifier bodies, over the legacy producer)
@pytest.fixture
def legacy(monkeypatch):
    monkeypatch.setattr(t5, "untiered", legacy_untiered)


@pytest.mark.parametrize("kind", ["features.build", "risk.historical", "adapter.artifact_from_report"])
@pytest.mark.parametrize("depth", [1, 2, 3, 6])
def test_a_neutral_node_between_a_legacy_untiered_producer_and_a_formal_consumer_does_not_launder_the_label(legacy, kind, depth):
    t5.test_pin_a_neutral_node_between_an_untiered_trainer_and_a_formal_consumer_launders_the_label(kind, depth)


def test_the_flag_survives_every_neutral_depth_and_a_formal_consumer_is_refused():
    cur = legacy_untiered()
    for d in range(6):
        v, cur = judge(f"m{d}", "features.build", [cur], t5.h(str(d)), None, env=ENF)
        assert inh.UNTIERED_FLAG in cur.label.data_flags and cur.label.tier == "unclaimed"
    v, a = judge("pf", "portfolio.construct", [cur], t5.h("f"), "formal", env=ENF)
    assert v.refused and a is None and any("no tier" in r for r in v.reasons)


def test_a_neutral_node_over_clean_inputs_does_not_get_the_flag_negative_control():
    _, snap = judge("snap", "data.snapshot", [], t5.h("0"), None, env=ENF)
    _, f = judge("feat", "features.build", [snap], t5.h("1"), None, env=ENF)
    assert inh.UNTIERED_FLAG not in f.label.data_flags
    v, a = judge("pf", "portfolio.construct", [f], t5.h("2"), "formal", env=ENF)
    assert v.final_verdict == "run_formal"


@pytest.mark.parametrize("name", ["test_control_direct_formal_consumer_of_an_untiered_trainer_is_refused_with_a_named_reason", "test_control_untiered_plus_exploratory_ancestor_never_formal",
                                  "test_control_untiered_claim_bearing_chain_stays_unclaimed_not_formal", "test_control_serialisation_clone_and_node_id_collision_keep_the_no_tier_taint",
                                  "test_control_forged_labels_and_dict_inputs_are_refused"])
def test_the_verifier_controls_hold_over_the_legacy_producer(legacy, name):
    getattr(t5, name)()


@pytest.mark.parametrize("env", [ENF, PERM], ids=["enforce", "unset"])
def test_the_guard_is_independent_of_the_environment(legacy, env):
    t5.test_control_the_guard_is_independent_of_the_environment(env)


@pytest.mark.parametrize("order", ["fc_first", "fc_last", "duplicate"])
def test_mixed_inputs_and_order_do_not_matter(legacy, order):
    t5.test_control_mixed_inputs_and_order_do_not_matter(order)


def test_a_diamond_with_one_untiered_parent_is_refused(legacy, rec):
    t5.test_control_a_diamond_with_one_untiered_parent_is_refused(rec)


def test_serialisation_and_cache_round_trip_keep_the_flag(tmp_path):
    from src.experiment import cache as cc
    fc = legacy_untiered()
    assert inh.UNTIERED_FLAG in inh.TaggedArtifact.from_json(fc.to_json()).label.data_flags
    payload = {"w": [1.0, 2.0]}
    ph = cc._payload_hash(payload)
    v, a = judge("fc", "portfolio.construct", [], ph, None, env=ENF)
    for root in (None, tmp_path / "c"):
        c = cc.ArtifactCache(root)
        key = c.put(t5.next_key(), payload, a)
        got, art = c.get(key, env=ENF)
        assert art.label == a.label and inh.UNTIERED_FLAG in art.label.data_flags
        v2, a2 = judge("pf", "portfolio.construct", [art], t5.h("d"), "formal", env=ENF)
        assert v2.refused and a2 is None


def test_a_dropped_flag_in_a_forged_label_does_not_verify():
    fc = legacy_untiered()
    forged = inh.TaggedArtifact(fc.payload_hash, fc.node_id, inh.Label("unclaimed", False, (), (), "claim_bearing_artifact"), fc.seal)
    v, a = judge("pf", "portfolio.construct", [forged], t5.h("d"), "formal", env=ENF)
    assert v.refused and a is None


def test_the_manifest_refuses_a_formal_tier_over_a_node_with_the_untiered_flag(rec):
    root, ident = rec
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=ENF)
    v_snap = judge("snap", "data.snapshot", [], "p1", None, env=ENF)[0]
    v_u, u = judge("fc", "portfolio.construct", [], "p3", None, env=ENF)
    v_feat, feat = judge("feat", "features.build", [snap, u], "p2", None, env=ENF)
    assert inh.UNTIERED_FLAG in feat.label.data_flags
    v_pf, _ = judge("pf", "portfolio.construct", [feat], "p4", "formal", env=ENF)
    assert v_pf.refused


# ------------------------------------------------------------------------------------------------ trivial keys
@pytest.mark.parametrize("val", ["z" * 32, "ab" * 32, "ab" * 33, "abcd" * 16, "wxyz" * 8, "ab" * 100_000, "00" * 32, "a" * 64, "0123" * 16])
def test_a_trivial_key_is_refused_even_at_32_bytes_or_more(monkeypatch, val):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    assert len(integrity.key()) >= 32
    v, a = judge("pf", "portfolio.construct", [], t5.h("a"), "formal", env=ENF)
    assert v.refused and a is None and v.seal is None and "trivial" in " ".join(v.reasons) + str(v)
    with pytest.raises(VerdictSealError):
        seal_verdict(v)


@pytest.mark.parametrize("val", [VARIED, "é" * 16 + "x", "z" * 31 + "y", "abcdefghijklmnopqrstuvwxyz012345"])
def test_a_varied_key_of_at_least_32_bytes_seals_and_round_trips(monkeypatch, val):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    v, a = judge("pf", "portfolio.construct", [], t5.h("a"), "formal", env=ENF)
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)


# ------------------------------------------------------------------------------------------------ key matrix replacements (the verifier's bodies with varied keys instead of 'ab'*32 / 'cd'*32)
A = VARIED            # 32 bytes, no repetition
B = "c19e52a7f03b6d84e2a1750c9b3f84d6e07a21c5d98b4f3e6a0172cb85d4e90f"


def _formal_verdict():
    return judge("pf", "portfolio.construct", [], t5.h("a"), "formal", env=ENF)


@pytest.mark.parametrize("val", [" ", "   ", "\n", "0", "00", A[:30], A[:60], "ab" * 15, "z" * 31, "é" * 11, "abcdefghijklmnopqrstuvwxyz0123"])
def test_a_short_or_blank_key_gives_no_seal_and_refuses_formal(monkeypatch, val):
    import dataclasses, hashlib, hmac
    from src.experiment.verdict import _verdict_bytes
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    v, a = _formal_verdict()
    assert v.refused and a is None and v.seal is None and "sealed" in " ".join(v.reasons)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A)
    good, art = _formal_verdict()
    assert good.final_verdict == "run_formal"
    for k in (b"", b"\x00", val.encode(), bytes.fromhex("00")):
        forged = dataclasses.replace(good, seal=hmac.new(k, _verdict_bytes(good), hashlib.sha256).hexdigest())
        assert not verify_verdict_seal(forged)


@pytest.mark.parametrize("val", [A, B, "é" * 16 + "x", "\ufeff" + A, A + "\n", "  " + A + "  ", A * 1000, "abcdefghijklmnopqrstuvwxyz012345"])
def test_a_varied_key_of_at_least_32_bytes_seals_and_round_trips_with_another_key_failing(monkeypatch, val):
    import dataclasses
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    assert len(integrity.key()) >= 32
    v, a = _formal_verdict()
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v) and not verify_verdict_seal(dataclasses.replace(v, reasons=(*v.reasons, "x")))
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "5d0e9a41b7c3f286e1a40d9c73b52f68a0e1d47c9b35f2806a1e4d7c0b93f5a2")
    assert not verify_verdict_seal(v)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab")
    assert not verify_verdict_seal(v)


def test_the_thirty_one_and_thirty_two_byte_boundary(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A[:62])
    assert len(integrity.key()) == 31 and _formal_verdict()[0].refused
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A)
    assert len(integrity.key()) == 32 and _formal_verdict()[0].final_verdict == "run_formal"
    with pytest.raises(VerdictSealError):
        monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A[:62])
        seal_verdict(_formal_verdict()[0])


def test_a_short_env_key_does_not_fall_back_to_a_good_key_file(monkeypatch, tmp_path):
    p = tmp_path / "k"
    p.write_text(B)
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    assert _formal_verdict()[0].refused
    monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY")
    integrity._cache.clear()
    v, _ = _formal_verdict()
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)


def test_the_env_key_takes_precedence_over_the_file_key(monkeypatch, tmp_path):
    p = tmp_path / "k"
    p.write_text(B)
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A)
    v, _ = _formal_verdict()
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)
    monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY")
    integrity._cache.clear()
    assert not verify_verdict_seal(v)


def test_a_trivial_key_file_gives_no_seal(monkeypatch, tmp_path):
    for content in ("ab" * 32, "cd" * 32):
        p = tmp_path / "k"
        p.write_text(content)
        monkeypatch.setattr(integrity, "key_path", lambda p=p: p)
        monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY", raising=False)
        integrity._cache.clear()
        v, a = _formal_verdict()
        assert v.refused and a is None and v.seal is None


def test_no_environment_variable_switches_the_trivial_key_refusal_off(monkeypatch):
    import os
    from src.experiment import verdict
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 32)
    for name in [n for n in dir(verdict) if "TRIVIAL" in n.upper() and n.isupper()]:
        assert False, f"verdict exposes {name}"
    for val in ("1", "true", "yes", "on"):
        monkeypatch.setenv("QUANT_ALLOW_TRIVIAL_SEAL_KEY", val)
        assert _formal_verdict()[0].refused
