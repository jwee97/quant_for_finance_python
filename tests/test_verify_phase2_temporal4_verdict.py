"""INDEPENDENT VERIFICATION round 4 (temporal v3 round-4 fixes): sealed verdicts, fail-closed judge(), the verdict walk, per-registry-entry policy checks (P25.06.01) and store-derived vintage (P24.08.01).
The verifier wrote none of the code. Synthetic data; real stored benchmark records on temp roots; no network; no holdout."""
from __future__ import annotations

import copy
import dataclasses

import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment import vintage
from src.experiment.nodes import judge_spec
from src.experiment.verdict import (EnvironmentRestrictions, VerdictSealError, judge, judge_benchmarked, seal_verdict, verify_verdict_seal)
from src.research import temporal_bridge as tb
from tests.phase2_v3_helpers import ENF, FLAG, PERM, POL, evidence, real_record
from tests.test_verify_phase2_temporal_v3_manifest import KW, canon, chain, rec  # noqa: F401  (rec is a fixture)

H = "artifact-v1:" + "a" * 64
HASHES = {n: "p" + n for n in ("snap", "feat", "fc", "pf")}


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 32)


GATED = sorted((c, REGISTRY.get(c).policy_id) for c in REGISTRY.ids() if REGISTRY.get(c).gated)


# ------------------------------------------------------------------------------------------------ P25.06.01 per registry entry
def test_every_registry_policy_has_exactly_one_gated_component_and_the_eleven_are_covered():
    pids = sorted(p for _, p in GATED)
    assert pids == sorted(bp.POLICIES) and len(pids) == 11
    for must in ("ml.forward_return.neural", "ml.factor_mlp", "tsfm.zero_shot", "dist.mdn_pnn", "scenario.generative", "network.gnn", "hedging.deep", "sde.neural", "pinn", "graph.forecast", "rl.deep"):
        assert must in pids


@pytest.mark.parametrize("comp,pid", GATED)
def test_formal_without_a_record_is_refused_through_every_public_entry(comp, pid):
    assert judge("n", comp, [], H, "formal", env=ENF)[0].refused                                      # policy_id not given: derived from the registry
    assert judge("n", comp, [], H, "formal", policy_id=pid, env=ENF)[0].refused
    assert judge("n", comp, [], H, "formal", policy_id=None, env=PERM)[0].refused
    assert judge("n", comp, [], H, "formal", env=FLAG)[0].refused
    for kw in ({}, {"benchmark_root": "/nonexistent"}, {"benchmark_root": "/tmp", "benchmark_identity": "sha256:" + "0" * 64}):
        v, a = judge_benchmarked("n", comp, [], H, "formal", env=ENF, **kw)
        assert v.refused and a is None, (comp, v.reasons)


@pytest.mark.parametrize("comp,pid", GATED)
def test_exploratory_output_is_labelled_unvalidated_and_the_floor_refuses_it(comp, pid):
    v, a = judge_benchmarked("n", comp, [], H, "exploratory", env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and a.label.claim_bearing and "n" in a.label.taint, (v.reasons)
    assert v.seal is None                                                                              # only formal verdicts are sealed
    v, a = judge_benchmarked("n", comp, [], H, "exploratory", env=ENF)
    assert v.refused and a is None and "operator floor" in " ".join(v.reasons)
    v, a = judge("n", comp, [], H, "exploratory", env=ENF)
    assert v.refused


@pytest.mark.parametrize("comp,pid", GATED)
def test_a_real_passed_record_makes_implemented_policies_formal_and_not_implemented_ones_refuse_even_so(comp, pid):
    root, ident, r = real_record(pid=pid)
    v, a = judge_benchmarked("n", comp, [], H, "formal", benchmark_root=root, benchmark_identity=ident, env=ENF)
    if bp.get(pid).runner_status == "not_implemented":
        assert v.refused and "no implemented benchmark runner" in " ".join(v.reasons)
    else:
        assert v.final_verdict == "run_formal" and a.label.tier == "formal" and verify_verdict_seal(v), v.reasons
        assert any(x.startswith("benchmark record ") for x in v.reasons)
    root2, ident2, _ = real_record(pid=pid, good=False)                                                # a preserved negative result
    v, a = judge_benchmarked("n", comp, [], H, "formal", benchmark_root=root2, benchmark_identity=ident2, env=ENF)
    assert v.refused and a is None


@pytest.mark.parametrize("comp,pid", [x for x in GATED if bp.get(x[1]).runner_status != "not_implemented"])
def test_a_record_of_another_policy_or_another_identity_never_authorises_a_node(comp, pid):
    other = next(p for _, p in GATED if p != pid and bp.get(p).runner_status != "not_implemented")
    root, ident, _ = real_record(pid=other)
    v, _a = judge_benchmarked("n", comp, [], H, "formal", benchmark_root=root, benchmark_identity=ident, env=ENF)
    assert v.refused
    root, ident, _ = real_record(pid=pid)
    v, _a = judge_benchmarked("n", comp, [], H, "formal", benchmark_root=root, benchmark_identity=ident[:-1] + ("0" if ident[-1] != "0" else "1"), env=ENF)
    assert v.refused


def test_a_covered_architecture_named_on_an_ungated_component_is_refused_and_a_forecaster_without_a_policy_too():
    for comp in ("features.build", "portfolio.construct", "risk.historical", "baseline.ridge", "execution.simulate"):
        for model in ("lstm", "gru", "transformer", "mdn", "ppo"):
            v, a = judge_benchmarked("n", comp, [], H, None, config={"model": model}, env=PERM)
            if bp.policy_for(model) is not None:
                assert v.refused and a is None, (comp, model, v.reasons)


def test_unknown_and_unclassified_components_cannot_be_judged():
    for bad in ("forecast.nope", "", "FORECAST.ML_NEURAL", "forecast.ml_neural ", "forecast.ml_neural\x00", "adapter"):
        with pytest.raises(inh.TaintError):
            judge("n", bad, [], H, "formal", env=ENF)
        v, a = judge_benchmarked("n", bad, [], H, "formal", env=ENF)
        assert v.refused and a is None


def test_every_registry_component_is_classified_so_judge_never_runs_without_policy_resolution():
    assert inh.check_roles() == []
    assert set(REGISTRY.ids()) == set(inh.ROLE_TABLE)


def test_a_subclass_of_a_labelled_artifact_or_a_forged_input_is_refused():
    _, snap = judge("snap", "data.snapshot", [], H, None, env=PERM)

    class Sub(inh.TaggedArtifact):
        pass
    try:
        s = Sub(snap.payload_hash, snap.label, snap.seal) if hasattr(snap, "seal") else None
    except Exception:
        s = None
    if s is not None:
        v, a = judge("f", "forecast.ml_neural", [s], H, "exploratory", env=PERM)
        assert v.refused
    v, a = judge("f", "forecast.ml_neural", [object()], H, "exploratory", env=PERM)
    assert v.refused and a is None


# ------------------------------------------------------------------------------------------------ seals
def _formal(rec_):
    root, ident = rec_
    return judge_benchmarked("fc", "forecast.ml_neural", [], H, "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)[0]


def test_a_formal_verdict_is_sealed_and_every_edit_breaks_the_seal(rec):
    v = _formal(rec)
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v) and len(v.seal) == 64 and int(v.seal, 16) >= 0
    edits = [dict(node_id="other"), dict(component="forecast.factor_mlp"), dict(requested_tier="exploratory"), dict(reasons=v.reasons + ("x",)), dict(reasons=v.reasons[:-1]), dict(final_verdict="run_exploratory"),
             dict(intrinsic_eligibility="exploratory_only"), dict(role="neutral_library_utility"), dict(effective_runtime_policy={**v.effective_runtime_policy, "gate_mode": "off"}),
             dict(environment_restrictions={**v.environment_restrictions, "operator_floor": False}), dict(label=dataclasses.replace(v.label, tier="exploratory", taint=("fc",))), dict(label=None)]
    for e in edits:
        assert not verify_verdict_seal(dataclasses.replace(v, **e)), e
    assert not verify_verdict_seal(dataclasses.replace(v, seal=None)) and not verify_verdict_seal(dataclasses.replace(v, seal=""))
    for s in (v.seal[:-1], v.seal[:32], v.seal.upper(), " " + v.seal, v.seal + "0", "0" * 64, v.seal[::-1], 12345):
        assert not verify_verdict_seal(dataclasses.replace(v, seal=s)), s


def test_a_seal_copied_from_another_verdict_does_not_transfer(rec):
    v = _formal(rec)
    _, snap = judge("snap", "data.snapshot", [], H, None, env=ENF)
    vf2 = judge_benchmarked("fc2", "forecast.ml_neural", [], H, "formal", benchmark_root=rec[0], benchmark_identity=rec[1], config={"model": "lstm"}, env=ENF)[0]
    assert v.seal != vf2.seal                                                                          # node id is covered
    assert not verify_verdict_seal(dataclasses.replace(vf2, seal=v.seal))
    other = judge("pf", "portfolio.construct", [judge_benchmarked("x", "forecast.ml_neural", [], H, "formal", benchmark_root=rec[0], benchmark_identity=rec[1], config={"model": "lstm"}, env=ENF)[1]], H, "formal", env=ENF)[0]
    assert other.final_verdict == "run_formal" and not verify_verdict_seal(dataclasses.replace(other, seal=v.seal))


def test_a_seal_made_under_another_key_does_not_verify(rec, monkeypatch):
    v = _formal(rec)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "cd" * 32)
    assert not verify_verdict_seal(v)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 32)
    assert verify_verdict_seal(v)


def test_without_a_durable_key_a_formal_verdict_is_refused_not_left_unsealed(rec, monkeypatch):
    from src.ml.deep import integrity
    monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY")
    monkeypatch.setattr(integrity, "_volatile", {str(integrity.key_path())})
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], H, "formal", benchmark_root=rec[0], benchmark_identity=rec[1], config={"model": "lstm"}, env=ENF)
    assert v.refused and a is None and "sealed" in " ".join(v.reasons)
    with pytest.raises(VerdictSealError):
        seal_verdict(v)


@pytest.mark.xfail(strict=True, reason="PIN T4-S1: a whitespace-only (or 1-byte hex like '00') QUANT_LAB_INTEGRITY_KEY is accepted by ml.deep.integrity.key() as an EMPTY / one-byte HMAC key, so every formal verdict seal is then "
                                       "computable by anyone (HMAC with the key b''). Sealing must refuse a key shorter than a minimum length. Operator-misconfiguration case; the seal is only as strong as the key")
def test_pin_an_empty_integrity_key_makes_no_seal(rec, monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "   ")
    import hashlib
    import hmac
    from src.experiment.verdict import _verdict_bytes
    try:
        v = _formal(rec)
    except Exception:
        return
    assert v.seal is None or v.seal != hmac.new(b"", _verdict_bytes(v), hashlib.sha256).hexdigest()


def test_the_manifest_refuses_formal_with_a_mixed_sealed_and_unsealed_or_forged_node(rec):
    root, ident = rec
    vs, _ = chain("formal", ENF, root, ident)
    ok = mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
    assert ok["node_verdicts"]["pf"]["final_verdict"] == "run_formal"
    for victim in ("fc", "pf"):
        bad = dict(vs)
        bad[victim] = dataclasses.replace(vs[victim], seal=None)
        with pytest.raises(iv.IdentityError, match="seal"):
            mf.build_manifest(canon("formal"), bad, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
        bad[victim] = dataclasses.replace(vs[victim], seal=vs[victim].seal[:-2] + ("00" if not vs[victim].seal.endswith("00") else "11"))
        with pytest.raises(iv.IdentityError, match="seal"):
            mf.build_manifest(canon("formal"), bad, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
        bad[victim] = dataclasses.replace(vs[victim], reasons=vs[victim].reasons + ("tampered",))
        with pytest.raises(iv.IdentityError, match="seal"):
            mf.build_manifest(canon("formal"), bad, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
    swapped = dict(vs)                                                                                  # a verdict of another node placed under this node id
    swapped["fc"] = vs["pf"]
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon("formal"), swapped, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)


def test_a_hand_built_formal_verdict_with_the_benchmark_note_but_no_seal_is_refused_in_the_manifest(rec):
    root, ident = rec
    vs, _ = chain("formal", ENF, root, ident)
    forged = dataclasses.replace(vs["fc"], seal="0" * 64)
    bad = dict(vs, fc=forged)
    with pytest.raises(iv.IdentityError, match="seal"):
        mf.build_manifest(canon("formal"), bad, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)


# ------------------------------------------------------------------------------------------------ judge_spec (the walk)
def test_judge_spec_runs_the_gated_node_through_the_record_lookup_and_defaults_the_tier_to_the_spec_mode(rec):
    root, ident = rec
    vs, arts = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    assert {n: v.final_verdict for n, v in vs.items()} == {"snap": "run_unclaimed", "feat": "run_unclaimed", "fc": "run_formal", "pf": "run_formal"} and verify_verdict_seal(vs["fc"]) and verify_verdict_seal(vs["pf"])
    vs, arts = judge_spec(canon("formal"), payload_hashes=HASHES, env=ENF)                              # no record: fc refused, pf refused for the missing lineage, nothing runs
    assert vs["fc"].refused and vs["pf"].refused and arts["fc"] is None and arts["pf"] is None
    vs, arts = judge_spec(canon("exploratory"), payload_hashes=HASHES, env=PERM)
    assert vs["fc"].final_verdict == "run_exploratory" and vs["pf"].final_verdict == "run_exploratory" and "fc" in arts["pf"].label.taint
    vs, arts = judge_spec(canon("exploratory"), payload_hashes=HASHES, env=ENF)
    assert vs["fc"].refused and vs["pf"].refused


def test_judge_spec_requested_tier_override_cannot_exceed_the_spec_gate_and_a_missing_payload_hash_is_an_error(rec):
    root, ident = rec
    vs, _ = judge_spec(canon("exploratory"), payload_hashes=HASHES, requested_tiers={"fc": "formal"}, env=ENF)       # asking formal for an exploratory-configured node still needs a record
    assert vs["fc"].refused
    with pytest.raises(KeyError):
        judge_spec(canon("exploratory"), payload_hashes={"snap": "p"}, env=PERM)


def test_judge_spec_diamond_and_refused_parent_propagation():
    from src.experiment import validate_spec
    from tests.test_verify_phase2_temporal_v3_manifest import node, spec
    s = spec("exploratory")
    s["nodes"].append(node("fc2", "forecast.ml_neural", {"model": "gru", "params": {"epochs": 3}, "research_mode": "formal", "horizon": 21}))
    s["edges"].append({"from": "feat.features", "to": "fc2.features"})
    s["nodes"].append(node("pf2", "portfolio.construct", {"objective": "risk_parity", "cost_bps": 1.0}))
    s["edges"] += [{"from": "fc2.forecast", "to": "pf2.forecast"}]
    v = validate_spec(s)
    if not v.ok:
        pytest.skip(f"fixture spec not valid: {v.issues}")
    hashes = {**HASHES, "fc2": "pfc2", "pf2": "ppf2"}
    vs, arts = judge_spec(v.spec, payload_hashes=hashes, env=PERM)
    assert vs["fc2"].refused and vs["pf2"].refused and vs["fc"].final_verdict == "run_exploratory" and vs["pf"].final_verdict == "run_exploratory"
    assert arts["fc2"] is None and arts["pf2"] is None


def test_every_registered_gated_kind_in_a_one_node_spec_is_judged_through_the_record_lookup():
    from src.experiment import validate_spec
    from tests.test_verify_phase2_temporal_v3_manifest import node
    for comp, pid in GATED:
        c = REGISTRY.get(comp)
        cfg = {"research_mode": "formal"}
        for f in c.fields:
            if f.name == "model":
                cfg["model"] = f.choices[0]
            elif f.name != "research_mode" and getattr(f, "default", None) is not None:
                cfg[f.name] = f.default
        s = {"spec_version": 1, "name": "x", "notes": "", "root_seed": 1, "nodes": [node("n", comp, cfg)], "edges": []}
        v = validate_spec(s)
        if not v.ok:
            continue
        vs, _ = judge_spec(v.spec, payload_hashes={"n": "p"}, env=ENF)
        assert vs["n"].refused, (comp, vs["n"].reasons)                                                  # formal without a record


@pytest.mark.xfail(strict=True, reason="PIN T4-V1 (label-level laundering one public call away): a policy-gated trainer judged with requested_tier=None yields final_verdict 'run_unclaimed' (label tier 'unclaimed', claim_bearing False), "
                                       "which is neither a formal verdict nor an explicit exploratory status (the P25.06.01 text says each such node obtains one or the other BEFORE running); a downstream judge('portfolio.construct', "
                                       "[that artifact], 'formal') then returns a SEALED run_formal verdict and a formal-labelled artifact with no benchmark record anywhere in its lineage. build_manifest and judge_spec catch it "
                                       "(claim-bearing roles must all be run_formal / the spec defaults the tier), a consumer that trusts labels only (e.g. the cache) would not")
def test_pin_an_untiered_gated_trainer_does_not_launder_a_formal_downstream_label():
    v, fc = judge_benchmarked("fc", "forecast.ml_neural", [], H, None, env=ENF)
    if v.refused:
        return
    v2, a2 = judge("pf", "portfolio.construct", [fc], H, "formal", env=ENF)
    assert v2.refused or a2.label.tier != "formal" or fc.label.tier != "unclaimed", (v.final_verdict, v2.final_verdict)


# ------------------------------------------------------------------------------------------------ P24.08.01 vintage derived from the read
def _planted(tmp_path, name="raw"):
    from src.dataplatform.revisions import RevisionStore
    s = RevisionStore(str(tmp_path / name), "ecb", "euro_fx_reference_rates")
    plant = [("x", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.0), ("x", "2024-01-02T00:00:00Z", "2024-02-03T00:00:00Z", 2.0), ("x", "2024-01-02T00:00:00Z", "2024-03-03T00:00:00Z", 3.0),
             ("x", "2024-01-05T00:00:00Z", "2024-01-06T00:00:00Z", 10.0), ("x", "2024-01-05T00:00:00Z", "2024-03-06T00:00:00Z", 11.0), ("y", "2024-01-02T00:00:00Z", "2024-01-04T00:00:00Z", 7.0)]
    for sr, vt, kt, val in plant:
        tb.strict_append(s, sr, vt, kt, val, received_at=kt)
    return s


def test_every_read_mode_returns_what_the_store_semantics_say_and_the_receipt_names_the_mode(tmp_path):
    s = _planted(tmp_path)
    vals = lambda rows: sorted((r.series, r.valid_time[:10], r.value) for r in rows)             # noqa: E731
    r, rc = tb.read_revisions(s, "first_release", series="x")
    assert vals(r) == [("x", "2024-01-02", 1.0), ("x", "2024-01-05", 10.0)] and rc["vintage"] == "first_release"
    r, rc = tb.read_revisions(s, "latest_vintage", series="x")
    assert vals(r) == [("x", "2024-01-02", 3.0), ("x", "2024-01-05", 11.0)] and rc["vintage"] == "latest_vintage" and rc["known_at"] is None
    for ka, want in (("2024-01-03T00:00:00Z", [1.0]), ("2024-01-06T00:00:00Z", [1.0, 10.0]), ("2024-02-03T00:00:00Z", [2.0, 10.0]), ("2024-03-05T23:59:59.999Z", [3.0, 10.0]), ("2024-03-06T00:00:00Z", [3.0, 11.0]),
                     ("2024-01-02T23:59:59.999Z", [])):
        for mode in ("point_in_time", "as_of"):
            r, rc = tb.read_revisions(s, mode, series="x", known_at=ka)
            assert sorted(x.value for x in r) == want and rc["vintage"] == mode and rc["rows"] == len(want) and rc["series"] == "x", (mode, ka)
    r, rc = tb.read_revisions(s, "first_release", series="x", known_at="2024-01-05T00:00:00Z")
    assert [x.value for x in r] == [1.0]                                                                  # first release known by then
    r, rc = tb.read_revisions(s, "latest_vintage")
    assert {x.series for x in r} == {"x", "y"}


def test_a_known_at_with_an_offset_or_without_a_zone_is_handled_strictly(tmp_path):
    s = _planted(tmp_path)
    r, _ = tb.read_revisions(s, "point_in_time", series="x", known_at="2024-01-03T01:00:00+01:00")
    assert [x.value for x in r] == [1.0]
    for bad in ("2024-01-03", "2024-01-03T00:00:00", "", None, 1704240000, float("nan")):
        with pytest.raises((ValueError, TypeError)):
            tb.read_revisions(s, "point_in_time", series="x", known_at=bad)


def test_a_receipt_is_a_dict_subclass_a_plain_dict_is_refused_and_a_forged_receipt_is_the_documented_residual(tmp_path):
    s = _planted(tmp_path)
    _, latest = tb.read_revisions(s, "latest_vintage")
    assert isinstance(latest, dict) and type(latest) is tb.VintageReceipt
    with pytest.raises(vintage.VintageError):
        vintage.from_receipts({"prices": dict(latest)})
    with pytest.raises(vintage.VintageError):
        vintage.from_receipts({"prices": tb.VintageReceipt(vintage="nonsense")})
    assert vintage.from_receipts({"prices": tb.VintageReceipt(vintage="point_in_time")}) == {"prices": "point_in_time"}     # forgeable in-process: not a security boundary (documented)
    assert vintage.from_receipts({}) == {}


def test_receipts_label_exploratory_manifests_and_latest_is_revised_data_and_refused_for_formal(tmp_path, rec):
    s = _planted(tmp_path)
    root, ident = rec
    _, latest = tb.read_revisions(s, "latest_vintage")
    _, fr = tb.read_revisions(s, "first_release")
    _, pit = tb.read_revisions(s, "point_in_time", known_at="2024-02-10T00:00:00Z")
    _, asof = tb.read_revisions(s, "as_of", known_at="2024-02-10T00:00:00Z")
    vs, _ = judge_spec(canon("exploratory"), payload_hashes=HASHES, env=PERM)
    m = mf.build_manifest(canon("exploratory"), vs, research_tier="exploratory", env=PERM, vintage_receipts={"prices": latest}, **KW)
    assert m["data_vintage"]["labels"] == ["revised-data"] and m["data_vintage"]["by_input"] == {"prices": "latest_vintage"} and m["vintage_provenance"]["source"] == "store_receipt"
    ids = {}
    for name, rcp in (("latest", latest), ("first", fr), ("pit", pit), ("asof", asof)):
        mm = mf.build_manifest(canon("exploratory"), vs, research_tier="exploratory", env=PERM, vintage_receipts={"prices": rcp}, **KW)
        ids[name] = (mm["vintage_provenance"]["execution_identity_v3"], mm["identities"]["execution_identity"])
    assert len({v[0] for v in ids.values()}) == 4 and len({v[1] for v in ids.values()}) == 1             # exec-v3 follows the vintage; exec-v2 unchanged
    vsf, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    for name, rcp in (("first", fr), ("pit", pit), ("asof", asof)):
        ok = mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": rcp}, **KW)
        assert ok["data_vintage"]["labels"] == []
    with pytest.raises(iv.IdentityError, match="revised-data"):
        mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": latest}, **KW)
    for tier in ("promotion",):
        if tier in mf.RESEARCH_TIERS:
            with pytest.raises(iv.IdentityError):
                mf.build_manifest(canon("formal"), vsf, research_tier=tier, env=ENF, vintage_receipts={"prices": latest}, **KW)


def test_declared_vintages_and_receipts_precedence_and_every_unspecified_or_revised_formal_combination(rec):
    root, ident = rec
    vsf, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    ds = KW["dataset_hashes"]
    refused = [dict(), dict(data_vintage={"prices": "unspecified"}), dict(data_vintage={"prices": "latest_vintage"}), dict(data_vintage={"prices": "revised-data"}), dict(data_vintage={"prices": "vintage-unspecified"}),
               dict(data_vintage={"prices": ""}), dict(data_vintage={"prices": "POINT_IN_TIME"}), dict(data_vintage={"prices": "point_in_time", "extra": "point_in_time"}), dict(data_vintage={}),
               dict(data_vintage={"other": "point_in_time"}), dict(data_vintage={"prices": None}), dict(data_vintage={"prices": ["point_in_time"]})]
    for kw in refused:
        with pytest.raises((iv.IdentityError, vintage.VintageError, TypeError)):
            mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, **KW, **kw)
    for good in ("point_in_time", "first_release", "as_of"):
        m = mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, data_vintage={"prices": good}, **KW)
        assert m["data_vintage"]["labels"] == [] and m["vintage_provenance"]["source"] == "declared"
    assert ds


def test_a_multi_input_formal_run_is_refused_when_any_one_input_is_latest(tmp_path, rec):
    root, ident = rec
    s = _planted(tmp_path)
    _, latest = tb.read_revisions(s, "latest_vintage")
    _, pit = tb.read_revisions(s, "point_in_time", known_at="2024-02-10T00:00:00Z")
    vsf, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    kw = {**KW, "dataset_hashes": {"prices": "dataset-v3:" + "a" * 64, "macro": "dataset-v3:" + "b" * 64}}
    with pytest.raises(iv.IdentityError, match="revised-data"):
        mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": pit, "macro": latest}, **kw)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": pit}, **kw)                # a dataset without a receipt
    ok = mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": pit, "macro": pit}, **kw)
    assert ok["data_vintage"]["labels"] == []


def test_a_receipt_is_reusable_across_datasets_it_is_not_bound_to_a_dataset_hash_documented_residual(tmp_path, rec):
    s = _planted(tmp_path)
    _, pit = tb.read_revisions(s, "point_in_time", known_at="2024-02-10T00:00:00Z")
    vs, _ = judge_spec(canon("exploratory"), payload_hashes=HASHES, env=PERM)
    a = mf.build_manifest(canon("exploratory"), vs, research_tier="exploratory", env=PERM, vintage_receipts={"prices": pit}, **KW)
    kw2 = {**KW, "dataset_hashes": {"prices": "dataset-v3:" + "9" * 64}}
    b = mf.build_manifest(canon("exploratory"), vs, research_tier="exploratory", env=PERM, vintage_receipts={"prices": pit}, **kw2)
    assert a["data_vintage"] == b["data_vintage"]                                                          # nothing ties the receipt to the dataset it labels (limitation, stated in the report)


def test_as_of_with_a_far_future_date_equals_latest_yet_is_not_labelled_revised_documented_residual(tmp_path):
    s = _planted(tmp_path)
    r1, rc = tb.read_revisions(s, "as_of", known_at="2099-01-01T00:00:00Z")
    r2, _ = tb.read_revisions(s, "latest_vintage")
    assert [x.value for x in r1] == [x.value for x in r2] and rc["vintage"] == "as_of"                    # a fixed-date vintage cannot know whether its date precedes the sample's decisions


def test_the_contract_adapter_refuses_every_zoneless_created(rec):
    from src.research import contracts as C
    from tests.test_verify_phase2_temporal_v3_manifest import formal_manifest
    m = formal_manifest(rec)
    for bad in ("2026-12-24T00:00:00", "2026-12-24", "", None, 0, "2026-12-24 00:00:00", "garbage", 1.5):
        with pytest.raises((C.ContractError, ValueError, TypeError)):
            mf.to_experiment_manifest_contract(m, created=bad, evidence_kind="simulated", source="simulated")
    ok = mf.to_experiment_manifest_contract(m, created="2026-12-24T00:00:00Z", evidence_kind="simulated", source="simulated")
    assert ok.experiment_id == m["manifest_id"]
