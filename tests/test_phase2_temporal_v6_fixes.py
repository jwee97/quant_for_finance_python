"""Temporal round 7 (P25.06.01): stored-report ceiling in judge(), verdict/label agreement in build_manifest, policy of the named architecture, plan_roles consistency, basic key entropy estimate. Synthetic data only."""
from __future__ import annotations

import dataclasses

import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, validate_spec
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment.verdict import VerdictSealError, _trivial_key, _verdict_bytes, judge, judge_benchmarked, seal_verdict, verify_verdict_seal
from src.ml.deep import integrity
from tests import test_verify_phase2_temporal6_verdict as t6
from tests.phase2_v3_helpers import ENF, FLAG, PERM, real_record
from tests.test_verify_phase2_temporal_v3_manifest import KW

STORED = "data.ml_experiment_report"
A = "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41"
B = "c19e52a7f03b6d84e2a1750c9b3f84d6e07a21c5d98b4f3e6a0172cb85d4e90f"
TEXT = "Tq9#vL2!xRb7@kZm4$Wn8&Yd5^Hc3*Jp6"


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A)
    integrity._cache.clear()


def fv():
    return judge("pf", "portfolio.construct", [], "artifact-v1:" + "a" * 64, "formal", env=ENF)


# ------------------------------------------------------------------------------------------------ stored report ceiling
@pytest.mark.parametrize("env", [ENF, PERM, FLAG], ids=["enforce", "unset", "flag"])
@pytest.mark.parametrize("tier", ["formal", None, "exploratory"])
def test_a_stored_report_verdict_never_exceeds_its_label(env, tier):
    v, a = judge("rep", STORED, [], "p1", tier, env=env)
    assert v.final_verdict != "run_formal" and v.seal is None
    if a is not None:
        assert {"run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict] == a.label.tier == "exploratory"


def test_under_the_operator_floor_a_stored_report_is_refused_and_unset_it_is_exploratory():
    assert judge("rep", STORED, [], "p1", "formal", env=ENF)[0].refused
    v, a = judge("rep", STORED, [], "p1", "formal", env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and a.label.taint


def test_a_formal_manifest_cannot_rest_on_a_stored_report_verdict(monkeypatch):
    raw = {"spec_version": 1, "name": "d", "notes": "n", "root_seed": 7, "nodes": [t6.node("rep", STORED, {"run_id": "r1"})], "edges": []}
    cs = validate_spec(raw).spec
    v, a = judge("rep", STORED, [], "p1", "formal", env=PERM)
    with pytest.raises(Exception):
        mf.build_manifest(cs, {"rep": v}, research_tier="formal", env=PERM, data_vintage={"prices": "point_in_time"}, **KW)


def test_build_manifest_refuses_any_verdict_that_disagrees_with_its_label():
    raw = {"spec_version": 1, "name": "d", "notes": "n", "root_seed": 7, "nodes": [t6.node("rep", STORED, {"run_id": "r1"})], "edges": []}
    cs = validate_spec(raw).spec
    v, a = judge("rep", STORED, [], "p1", "exploratory", env=PERM)
    bad = dataclasses.replace(v, final_verdict="run_unclaimed")
    with pytest.raises(Exception, match="label"):
        mf.build_manifest(cs, {"rep": bad}, research_tier="exploratory", env=PERM, data_vintage={"prices": "point_in_time"}, **KW)


# ------------------------------------------------------------------------------------------------ R6-P1, plan_roles
@pytest.mark.parametrize("model", ["chronos", "mdn", "wgan_gp"])
def test_a_node_whose_model_belongs_to_another_policy_is_refused(model):
    root, ident, _ = real_record(spec={"model": model, "seed": 1})
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], "artifact-v1:" + "a" * 64, "formal", benchmark_root=root, benchmark_identity=ident, config={"model": model}, env=ENF)
    assert v.refused and a is None and "belongs to benchmark policy" in " ".join(v.reasons)


def test_a_model_listed_by_the_nodes_own_policy_is_not_refused_by_the_policy_check():
    for comp, pid in (("forecast.ml_neural", "ml.forward_return.neural"), ("forecast.network_gnn", "network.gnn")):
        m = bp.get(pid).architectures[0]
        root, ident, _ = real_record(pid=pid, spec={"model": m, "seed": 1})
        v, a = judge_benchmarked("n", comp, [], "artifact-v1:" + "a" * 64, "formal", benchmark_root=root, benchmark_identity=ident, config={"model": m}, env=ENF)
        assert "belongs to benchmark policy" not in " ".join(v.reasons)


def test_plan_roles_plans_a_gated_node_without_a_tier_as_exploratory_like_judge():
    plan = inh.plan_roles(["fc"], {}, {"fc": "forecast.ml_neural"}, {})
    assert plan["fc"]["tier"] == "exploratory" and plan["fc"]["claim_bearing"] and plan["fc"]["taint"] == ["fc"]
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], "p", None, env=PERM)
    assert a.label.tier == plan["fc"]["tier"]


# ------------------------------------------------------------------------------------------------ keys (varied replacements; S14.0.27 floor: >=32 bytes and >=4 distinct values)
@pytest.mark.parametrize("val", [A, B, TEXT, "\ufeff" + TEXT, A.upper(), "  " + A + "  "])
def test_a_genuinely_varied_key_seals_round_trips_and_other_keys_do_not_verify(monkeypatch, val):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    integrity._cache.clear()
    v, a = fv()
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v) and not verify_verdict_seal(dataclasses.replace(v, reasons=(*v.reasons, "x")))
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", B if val != B else A)
    assert not verify_verdict_seal(v)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab")
    assert not verify_verdict_seal(v)


def test_the_31_and_32_byte_boundary_with_a_varied_key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A[:62])
    assert fv()[0].refused
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A)
    assert len(integrity.key()) == 32 and fv()[0].final_verdict == "run_formal"
    good = fv()[0]
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", A[:62])
    with pytest.raises(VerdictSealError):
        seal_verdict(dataclasses.replace(good, seal=None))


def test_no_path_in_experiment_seals_a_verdict_under_a_short_key(monkeypatch):
    good, _ = fv()
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    root, ident, _ = real_record()
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], "artifact-v1:" + "a" * 64, "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    assert v.refused and v.seal is None and a is None
    with pytest.raises(VerdictSealError):
        seal_verdict(dataclasses.replace(good, seal=None))
    with pytest.raises(integrity.KeyUnavailable):
        integrity.sign_durable(b"x")


@pytest.mark.parametrize("val", ["abcdefghi" * 4, "abcd" * 8 + "e", bytes(range(1, 33)).hex(), "passwordpasswordpasswordpassword1", "\ufeff" + "ab" * 32, "xyz" + "ab" * 32, "z" * 32, "abcd" * 16])
def test_the_entropy_estimate_refuses_guessable_patterns(val):
    assert _trivial_key(val.encode() if not all(c in "0123456789abcdef" for c in val) or len(val) % 2 else bytes.fromhex(val))


def test_the_entropy_estimate_accepts_random_looking_keys():
    import os
    for _ in range(200):
        assert not _trivial_key(os.urandom(32))
    for k in (A, B):
        assert not _trivial_key(bytes.fromhex(k))
    assert not _trivial_key(TEXT.encode())


# ------------------------------------------------------------------------------------------------ wave1c premise drift (round-5 record_schema)
def test_audit_a_healthy_store_is_unchanged_and_a_fetch_record_without_dataset_is_a_record_schema_finding(tmp_path):
    import json
    from tests import test_phase2_wave1c_fixes as w
    from src.dataplatform.rawstore import _canon, sha256_hex
    s, rec, root = w.fresh(tmp_path)
    a = s.audit()
    assert a["ok"] and a["objects"] == 1 and a["fetch_records"] == 1 and a["problems"] == []
    p = root / "fetches" / f"{rec.fetch_id}.json"
    d = json.loads(p.read_text())
    del d["dataset"]
    d.pop("record_sha256")
    d["record_sha256"] = sha256_hex(_canon(d).encode())
    p.chmod(0o644)
    p.write_text(json.dumps(d))
    ks = w.kinds(s.audit())
    assert "record_schema" in ks and not s.audit()["ok"]
