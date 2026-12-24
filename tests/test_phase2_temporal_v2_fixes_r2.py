"""Round-2 fixes for the temporal v2 / latency / identity / tier work (new tests only). Also the CORRECTED versions of older controls that encoded behaviour the round-2 fixes had to change:
formal manifests now need a benchmark record for every gated node (B2), a ledger-bound entry is never served without a scope (C6), pins and recency are persisted per directory (C7).
Synthetic data only; no network; no protected holdout."""
from __future__ import annotations

import datetime as dt
import multiprocessing as mp
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import policy as bp
from src.dataplatform import latency as lt
from src.dataplatform import temporal_v2 as tv
from src.dataplatform.temporal import TemporalError
from src.experiment import REGISTRY, validate_spec
from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment.verdict import EnvironmentRestrictions, judge, judge_benchmarked
from tests.test_phase2_temporal_v2_fixes import DEPS, DS, ENF, FLAG, PERM, POL, _build, _canon, _formal_verdicts, _verdicts

NY = tv.TimezonePolicy("ny", "America/New_York")
LEDGER = {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "h1", "assets": ["NVDA"], "covers_from": "2008-01-02", "covers_through": "2026-12-22"}]}
WIN = ("2020-01-01T00:00:00Z", "2020-12-31T00:00:00Z")


def _k(i):
    return "exec-v2:" + f"{i:064x}"


def _art(payload):
    return judge("fc", "forecast.ml_neural", [], cc._payload_hash(payload), "exploratory", policy_id=POL, env=PERM)[1]


# ------------------------------------------------------------------------------------------------------------------ D1, D2
@pytest.mark.parametrize("text", ["3000-01-01T00:00:00Z", "0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z", "2262-04-12T00:00:00Z", "1677-09-21T00:00:00Z"])
def test_out_of_range_aware_instants_are_typed_errors_everywhere(text):
    with pytest.raises(TemporalError):
        tv.to_utc_ns(text)
    with pytest.raises(TemporalError):
        tv.instant_key(text)
    with pytest.raises(TemporalError):
        tv.TemporalRecordV2(valid_time=text)
    with pytest.raises(TemporalError):
        tv.read_record({"event_time": text})
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("fixed", delay_seconds=1).apply(dt.datetime(1, 1, 1, tzinfo=dt.timezone.utc))
    for obj in (dt.datetime(1, 1, 1, tzinfo=dt.timezone.utc), pd.Timestamp("2200-01-01", tz="UTC").to_pydatetime().replace(year=3000)):
        with pytest.raises(TemporalError):
            tv.to_utc_ns(obj)


def test_in_range_edges_are_still_accepted():
    for text in ("2262-04-11T23:47:16.854775807Z", "1677-09-21T00:12:43.145224193Z"):
        assert tv.to_utc_ns(text).value is not None


@pytest.mark.parametrize("bad", ["20240101", "2024-W01-1", "2024W011", "2024-1-1", " 2024-01-01", "2024-01-01 ", "2024-02-30", "２０２４-01-01", "2024-01-01T00:00", 20240101, None])
def test_holidays_are_exactly_yyyy_mm_dd(bad):
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=(bad,))


def test_a_valid_holiday_still_works_and_latency_source_has_no_fromisoformat():
    r = lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2024-01-02",))
    assert r.apply(pd.Timestamp("2024-01-01T15:00:00Z")) == pd.Timestamp("2024-01-03T13:30:00Z")        # 02 is a holiday: next business day is 03, 08:30 EST = 13:30Z
    assert "fromisoformat(" not in Path(lt.__file__).read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------------ R1b
def test_consumers_treat_an_unrecorded_receipt_as_missing(tmp_path):
    from src.dataplatform import revisions as drv
    from src.research.dataplatform_bridge import asset_provenance, receipt_time, research_provenance
    from src.research.temporal_bridge import strict_append
    s = drv.RevisionStore(str(tmp_path / "raw"), "ecb", "euro_fx_reference_rates")
    strict_append(s, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1)
    strict_append(s, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-04T00:00:00Z", 1.2, received_at="2024-01-04T01:00:00Z")
    recs = sorted(s.raw.records(), key=lambda r: r.retrieved_at)
    missing, real = [r for r in recs if r.params.get("receipt_recorded") is False][0], [r for r in recs if "receipt_recorded" not in r.params][0]
    assert receipt_time(missing) is None and receipt_time(real) == real.retrieved_at
    assert research_provenance(missing).available_through is None and "receipt time not recorded" in research_provenance(missing).label
    assert asset_provenance(missing)["observed_at"] == "not_recorded" and "1970" not in str(asset_provenance(missing))
    assert research_provenance(real).available_through == real.retrieved_at


# ------------------------------------------------------------------------------------------------------------------ S1, M3b-d, I2
def test_every_manifest_reader_refuses_an_unknown_version():
    m = _build()
    for v in (99, 0, 2, "1", True, None):
        m2 = {**m, "manifest_version": v}
        for fn in (mf.build_report, mf.seal_manifest, lambda x: mf.verify_manifest_seal({"manifest": x, "seal": {"mode": "unkeyed-sha256", "digest": "0"}}),
                   lambda x: mf.to_experiment_manifest_contract(x, created="2024-01-01T00:00:00Z", evidence_kind="simulated", source="simulated")):
            with pytest.raises(iv.IdentityError, match="version"):
                fn(m2)
    assert mf.build_report(m)["manifest_id"] == m["manifest_id"]


@pytest.mark.parametrize("tier", ["Formal", "FORMAL", " formal", "formal ", "Promotion", "x", "gold", "Exploratory", "", None, 5, True])
def test_research_tier_is_a_closed_exact_vocabulary(tier):
    with pytest.raises(iv.IdentityError):
        _build(research_tier=tier)


def test_promotion_is_bounded_like_formal(monkeypatch):
    with pytest.raises(iv.IdentityError):
        _build(research_tier="promotion")                                      # exploratory verdicts
    fv = _formal_verdicts(monkeypatch)
    with pytest.raises(iv.IdentityError, match="hindsight|point-in-time"):
        mf.build_manifest(_canon(), fv, dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="promotion", env=PERM, data_vintage={"prices": "latest_vintage"})
    m = mf.build_manifest(_canon(), fv, dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="promotion", env=PERM, data_vintage={"prices": "as_of"})
    assert m["inputs"]["research_tier"] == "promotion"
    assert _build(research_tier="exploratory")["inputs"]["research_tier"] == "exploratory"


def test_a_tuple_key_holding_an_object_is_refused_but_data_tuples_are_typed():
    class Thing:
        pass
    base = dict(semantic_hash="dag-v2:" + "1" * 64, dataset_hashes=DS, code_revision="r", dependency_versions=DEPS, seed=1, research_tier="exploratory", policy_version=1)
    with pytest.raises(iv.IdentityError):
        iv.execution_identity(**base, effective_policy={"a": {(Thing(),): 1}})
    with pytest.raises(iv.IdentityError):
        iv.execution_identity(**base, effective_policy={"a": {((1, Thing()),): 1}})
    a = iv.execution_identity(**base, effective_policy={"a": {(1, "x"): 1}})
    assert a == iv.execution_identity(**base, effective_policy={"a": {(1, "x"): 1}}) != iv.execution_identity(**base, effective_policy={"a": {("1", "x"): 1}})


# ------------------------------------------------------------------------------------------------------------------ B1-B4, V3, B2 manifest
def _evidence(pid, spec):
    from tests.test_verify_phase2_temporal_v2r2_tiers import evidence
    return evidence(pid, spec=spec)


def test_a_record_authorises_only_the_configuration_it_was_run_for(tmp_path):
    rec = bp.record(tmp_path, _evidence(POL, {"model": "gru", "seed": 1}))
    ident = rec["identity"]["hash"]
    kw = dict(benchmark_root=tmp_path, benchmark_identity=ident, env=PERM)
    assert judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", config={"model": "lstm"}, **kw)[0].refused
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", config={"model": "gru"}, **kw)
    assert v.final_verdict == "run_formal" and any(r.startswith("benchmark record ") for r in v.reasons)
    assert judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", config={"model": "gru", "seed": 2}, **kw)[0].refused
    assert judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", config={"model": "gru", "seed": 1}, **kw)[0].final_verdict == "run_formal"


def test_an_ungated_forecaster_component_is_refused_even_without_a_model_name(monkeypatch):
    from src.experiment import Component, Port, Registry
    reg = Registry()
    reg.register(Component("forecast.ungated", "forecaster", "x", (Port("snapshot", "DataSnapshot"),), (Port("forecast", "AlphaForecast"),), (), library_reason="a converter that trains nothing and only reshapes columns here"))
    monkeypatch.setitem(inh.ROLE_TABLE, "forecast.ungated", "claim_bearing_artifact")
    v, a = judge_benchmarked("n", "forecast.ungated", [], "h", "exploratory", env=PERM, registry=reg)
    assert v.refused and a is None and any("without a policy" in r or "declares no benchmark policy" in r for r in v.reasons)


@pytest.mark.parametrize("bad", ["Formal", "FORMAL", "formal ", "library", "promotion", "none", "", 5, True, 1.5, [], {}])
def test_an_unknown_requested_tier_is_a_refused_verdict(bad):
    v, a = judge("n", "forecast.ml_neural", [], "h", bad, policy_id=POL, env=PERM)
    assert v.refused and a is None
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], "h", bad, env=PERM)
    assert v.refused and a is None
    v, a = judge("n", "features.build", [], "h", bad, env=PERM)
    assert v.refused and a is None


def test_the_lowered_gate_matrix_is_consistent_for_requested_and_inherited_formal():
    _, f = judge("f", "forecast.ml_neural", [], "hf", "formal", policy_id=POL, env=PERM)
    for env in (FLAG, EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "off"})):
        for comp, req in (("forecast.ml_neural", None), ("forecast.ml_neural", "formal"), ("features.build", None), ("portfolio.construct", None)):
            v, a = judge("n", comp, [f], "h", req, policy_id=POL if comp == "forecast.ml_neural" else None, env=env)
            assert v.refused and a is None, (comp, req, env.effective_mode)
    v, _ = judge("n", "forecast.ml_neural", [f], "h", None, policy_id=POL, env=ENF)
    assert v.final_verdict == "run_formal"
    v, _ = judge("n", "forecast.ml_neural", [f], "h", "exploratory", policy_id=POL, env=FLAG)
    assert v.final_verdict == "run_exploratory"


def test_a_formal_manifest_needs_a_benchmark_record_for_every_gated_node(monkeypatch):
    with pytest.raises(iv.IdentityError, match="without a record"):
        mf.build_manifest(_canon(), _verdicts(ENF, "formal"), dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="formal", env=ENF)
    fv = _formal_verdicts(monkeypatch, ENF)
    m = mf.build_manifest(_canon(), fv, dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"})
    assert {n: v["final_verdict"] for n, v in m["node_verdicts"].items()} == {"snap": "run_unclaimed", "feat": "run_unclaimed", "fc": "run_formal", "pf": "run_formal"}
    assert m["data_vintage"]["labels"] == [] and m["manifest_id"].startswith("manifest-v1:")
    e = mf.build_manifest(_canon(), _verdicts(ENF if False else PERM), dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)
    assert e["identities"]["execution_identity"] != m["identities"]["execution_identity"]            # the corrected tier-identity control
    em = mf.to_experiment_manifest_contract(m, created="2024-01-01T00:00:00Z", evidence_kind="simulated", source="simulated")
    assert em.experiment_id == m["manifest_id"]


# ------------------------------------------------------------------------------------------------------------------ ML provenance (P25.02.03)
def _ml_record():
    h = lambda c: c * 64                                                                                  # noqa: E731
    return {"version": 1, "identity": h("a"), "created": "2024-01-01 00:00:00", "data": {"data_hash": h("b")}, "code": {"sha256": h("c"), "git_commit": None}, "environment": {"sha256": h("d")},
            "hardware": {"backend": "cpu"}, "config": {"hash": h("e"), "merged": {"seed": 3}}, "seeds": {"seed": 3}, "features": {"hash": h("f")}, "folds": {"hash": h("1")}, "output_contract": {"hash": None}}


def test_ml_provenance_record_is_folded_into_the_manifest_read_only():
    rec = _ml_record()
    m = _build(ml_provenance=rec)
    assert m["ml_provenance"] == {"version": 1, "identity": "a" * 64, "data_hash": "b" * 64, "code_hash": "c" * 64, "config_hash": "e" * 64, "features_hash": "f" * 64, "environment_hash": "d" * 64,
                                  "seed": 3, "hardware_backend": "cpu"}
    assert _build()["ml_provenance"] is None and m["manifest_id"] != _build()["manifest_id"]
    assert _build(ml_provenance=_ml_record())["manifest_id"] == m["manifest_id"]
    for bad in ({**rec, "version": 2}, {k: v for k, v in rec.items() if k != "data"}, {**rec, "identity": "zz"}, {**rec, "seeds": {"seed": True}}, {**rec, "hardware": None}, "x", None and 1):
        if bad is None:
            continue
        with pytest.raises(iv.IdentityError):
            _build(ml_provenance=bad)
    assert rec == _ml_record()                                                                            # the record is not modified


def test_a_real_ml_provenance_record_has_the_shape_the_adapter_reads():
    pytest.importorskip("src.ml.provenance")
    from src.ml import provenance as mp_
    src = Path(mp_.__file__).read_text(encoding="utf-8")
    for needle in ('"identity": identity', '"data": data', '"code": code', '"environment": env', '"hardware": hardware_record()', '"config": {"hash": chash', '"seeds": seed_policy(cfg)', '"features": features'):
        assert needle in src


# ------------------------------------------------------------------------------------------------------------------ C5, C6, C7
def test_an_entry_stored_under_a_ledger_is_never_served_without_one_or_without_a_scope(tmp_path):
    for root in (None, tmp_path / "c"):
        c = cc.ArtifactCache(root)
        c.put(_k(1), {"w": 1}, _art({"w": 1}), holdout_ledger=LEDGER)
        with pytest.raises(cc.CacheRefusal, match="supply the ledger"):
            c.get(_k(1), env=PERM)                                                                           # C5: omission is not a bypass
        with pytest.raises(cc.CacheRefusal, match="what it covers is unknown"):
            c.get(_k(1), env=PERM, holdout_ledger=LEDGER)                                                    # C6: no scope anywhere
        assert c.get(_k(1), env=PERM, holdout_ledger=LEDGER, assets=["AAPL"], window=WIN) is not None            # the caller states a scope that clears
        c.put(_k(2), {"w": 2}, _art({"w": 2}), holdout_ledger=LEDGER, assets=["NVDA"], window=WIN)
        with pytest.raises(cc.CacheRefusal, match="consumed holdout"):
            c.get(_k(2), env=PERM, holdout_ledger=LEDGER)                                                    # derived from the ENTRY's own scope, nothing re-stated
        c.put(_k(3), {"w": 3}, _art({"w": 3}), holdout_ledger=LEDGER, assets=["MSFT"], window=WIN)
        assert c.get(_k(3), env=PERM, holdout_ledger=LEDGER) is not None
        with pytest.raises(cc.CacheRefusal):
            c.get(_k(3), env=PERM, holdout_ledger=LEDGER, assets=["NVDA"], window=WIN)


def _writer(args):
    root, base = args
    from src.experiment import cache as c2
    from tests.test_phase2_temporal_v2_fixes_r2 import _art as art, _k as k
    c = c2.ArtifactCache(root, max_entries=5)
    for i in range(6):
        try:
            c.put(k(base + i), {"w": base + i}, art({"w": base + i}))
        except c2.CacheRefusal:
            pass
    return True


def test_the_bound_holds_per_directory_for_two_instances_and_for_four_processes(tmp_path):
    a, b = cc.ArtifactCache(tmp_path / "c", max_entries=3), cc.ArtifactCache(tmp_path / "c", max_entries=3)
    for i in range(3):
        a.put(_k(i), {"w": i}, _art({"w": i}))
        b.put(_k(100 + i), {"w": i}, _art({"w": i}))
    assert len(list((tmp_path / "c").glob("exec-v2_*.json"))) == 3 and len(a) == len(b) == 3
    root = tmp_path / "p"
    with mp.get_context("spawn").Pool(4) as pool:
        assert all(pool.map(_writer, [(str(root), 1000 * (j + 1)) for j in range(4)]))
    assert len(list(root.glob("exec-v2_*.json"))) <= 5 and not list(root.glob("*.tmp"))


def test_a_pin_is_honoured_by_every_instance_and_recency_survives_a_restart(tmp_path):
    a = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    a.put(_k(1), {"w": 1}, _art({"w": 1}))
    a.put(_k(2), {"w": 2}, _art({"w": 2}))
    a.pin(_k(1))
    b = cc.ArtifactCache(tmp_path / "c", max_entries=2)                                                      # another instance: the pin is in the entry file
    b.put(_k(3), {"w": 3}, _art({"w": 3}))
    assert b.get(_k(1)) is not None and b.get(_k(2)) is None
    a.unpin(_k(1))
    b.get(_k(1))
    c = cc.ArtifactCache(tmp_path / "c", max_entries=2)                                                      # restart: key 1 was used last, so key 3 is evicted first
    c.put(_k(4), {"w": 4}, _art({"w": 4}))
    assert c.get(_k(3)) is None and c.get(_k(1)) is not None


def test_corrupt_entry_files_are_noticed_when_the_directory_is_read(tmp_path):
    a = cc.ArtifactCache(tmp_path / "c")
    a.put(_k(1), {"w": 1}, _art({"w": 1}))
    p = next((tmp_path / "c").glob("exec-v2_*.json"))
    p.write_text("{not json")
    assert ("corrupt", p.name) in cc.ArtifactCache(tmp_path / "c").events


# ------------------------------------------------------------------------------------------------------------------ corrected equivalents of older verifier controls (new file; the old assertions are left to the next verifier)
def _fm(monkeypatch, env=ENF, **kw):
    return mf.build_manifest(_canon(), _formal_verdicts(monkeypatch, env), dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="formal", env=env, **kw)


def test_corrected_latest_vintage_is_revised_data_and_cannot_support_a_formal_run(monkeypatch):
    m = _build(research_tier="exploratory", data_vintage={"prices": "latest_vintage"})
    assert m["data_vintage"]["labels"] == ["revised-data"] and m["data_vintage"]["by_input"] == {"prices": "latest_vintage"}
    assert "revised-data" in mf.render_report_markdown(mf.build_report(m))
    with pytest.raises(iv.IdentityError, match="revised-data|point-in-time"):
        _fm(monkeypatch, data_vintage={"prices": "latest_vintage"})
    for dv in ({"prices": "point_in_time"}, {"prices": "first_release"}, {"prices": "as_of"}):
        assert _fm(monkeypatch, data_vintage=dv)["data_vintage"]["labels"] == []


def test_corrected_formal_with_an_unspecified_vintage_is_recorded_not_refused(monkeypatch):
    m = _fm(monkeypatch)
    assert m["data_vintage"]["labels"] == ["vintage-unspecified"] and m["inputs"]["research_tier"] == "formal"
    assert _fm(monkeypatch, data_vintage={"prices": "unspecified"})["data_vintage"]["labels"] == ["vintage-unspecified"]


def test_corrected_a_forged_formal_verdict_without_a_record_note_is_refused_but_a_forged_note_is_trusted(monkeypatch):
    """The in-process trust limit remains (an unsealed verdict): a rewritten verdict that also carries the 'benchmark record' note is accepted. Without the note (the earlier forgery) it is now refused."""
    import dataclasses
    v = _formal_verdicts(monkeypatch, ENF)
    ex, _ = judge("fc", "forecast.ml_neural", [], "p3", "exploratory", policy_id=POL, env=PERM)
    forged = dataclasses.replace(ex, final_verdict="run_formal", environment_restrictions=ENF.as_dict(), label=inh.Label("formal", True, (), (), "claim_bearing_artifact"))
    bad = {**v, "fc": forged}
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(_canon(), bad, dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"})
    noted = dataclasses.replace(forged, reasons=forged.reasons + ("benchmark record forged-by-hand",))
    m = mf.build_manifest(_canon(), {**v, "fc": noted}, dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"})
    assert m["node_verdicts"]["fc"]["final_verdict"] == "run_formal" and m["node_verdicts"]["fc"]["requested_tier"] == "exploratory"
