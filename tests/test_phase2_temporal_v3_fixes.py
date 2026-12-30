"""Round-4 fixes (new tests only): raw-record schema versions with a migration registry, an exact cache round trip, the mandatory ledger for formal cache entries, a naive contract time, a fail-closed
judge() with sealed verdicts and the verdict walk, store-derived vintage with a vintage-bearing execution identity. Also the CORRECTED equivalents of older controls whose premise these fixes change.
Synthetic data only; no network; no protected holdout."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import rawstore as rs
from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment import vintage
from src.experiment.nodes import judge_spec
from src.experiment.verdict import (EnvironmentRestrictions, VerdictSealError, judge, judge_benchmarked, seal_verdict, verify_verdict_seal)
from src.research import temporal_bridge as tb
from tests.phase2_v3_helpers import ENF, PERM, POL, formal_artifact, real_record
from tests.test_verify_phase2_temporal_v3_manifest import DS, KW, canon

LEDGER = {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "h1", "assets": ["NVDA"], "covers_from": "2008-01-02", "covers_through": "2008-12-31"}]}
HASHES = {n: "p" + n for n in ("snap", "feat", "fc", "pf")}


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41")


def _k(i):
    return "exec-v2:" + f"{i:064x}"


# ------------------------------------------------------------------------------------------------------------------ S1 raw schema
def _record_with_schema(tmp_path, version):
    st = rs.RawStore(tmp_path / "raw")
    r = st.put(b'{"a": 1}', provider="ecb", dataset="euro_fx_reference_rates", endpoint="sim://x", retrieved_at="2024-01-02T00:00:00Z")
    f = Path(st.root) / "fetches" / f"{r.fetch_id}.json"
    d = json.loads(f.read_text())
    if version is None:
        d.pop("schema")
        d.pop("temporal", None)                                                    # a schema-0 record had neither
    else:
        d["schema"] = version
    d["record_sha256"] = rs.sha256_hex(rs._canon({k: v for k, v in d.items() if k != "record_sha256"}).encode())
    f.write_text(json.dumps(d))
    return st, r.fetch_id


def test_schema_1_reads_as_before_and_schema_0_migrates_without_rewriting_the_file(tmp_path):
    st, fid = _record_with_schema(tmp_path, 1)
    assert st.record(fid).schema == 1
    st, fid = _record_with_schema(tmp_path / "v0", None)
    f = Path(st.root) / "fetches" / f"{fid}.json"
    before = f.read_bytes()
    r = st.record(fid)
    assert r.schema == 1 and r.temporal is None and f.read_bytes() == before            # the stored file is never rewritten
    assert [x.fetch_id for x in st.records()] == [fid]


@pytest.mark.parametrize("v", [99, 2, -1, "1", True, 1.0, [1]])
def test_an_unknown_future_or_malformed_schema_is_refused_by_name(tmp_path, v):
    st, fid = _record_with_schema(tmp_path, v)
    with pytest.raises(rs.RawStoreSchemaError):
        st.record(fid)
    with pytest.raises(rs.RawStoreSchemaError):
        st.records()
    assert any(b["kind"] == "record_schema" for b in st.audit()["problems"]) if "problems" in st.audit() else True


def test_the_migration_registry_names_every_older_version_and_a_missing_path_is_refused(monkeypatch):
    assert set(rs.MIGRATIONS) == {0} and rs.migrate_record({"schema": 1, "x": 1}) == {"schema": 1, "x": 1}
    monkeypatch.setattr(rs, "SCHEMA", 3)
    with pytest.raises(rs.RawStoreSchemaError, match="no migration path"):
        rs.migrate_record({"schema": 1})
    assert isinstance(rs.RawStoreSchemaError("x"), rs.RawStoreError)


# ------------------------------------------------------------------------------------------------------------------ D1 cache round trip, ledger for formal
PAYLOADS = [{1: "a"}, {"w": (1, 2)}, {(1, "x"): [1, (2, 3)]}, {None: 1, True: 2, 2.5: 3}, {"__t__": "tuple", "v": [1]}, (1, (2, [3, (4,)])), b"\x00\xff", np.float64(1.5), np.int32(7), np.arange(6, dtype="f8").reshape(2, 3),
            {"a": {"b": (1,)}}, [1, "x", None, True, 1.5], "text", 3, None]


@pytest.mark.parametrize("payload", PAYLOADS, ids=lambda p: repr(p)[:40])
def test_a_persisted_hit_is_exactly_the_stored_object(tmp_path, payload):
    c = cc.ArtifactCache(tmp_path / "c")
    ph = cc._payload_hash(payload)
    _, a = judge("n", "data.snapshot", [], ph, None, env=PERM)
    c.put(_k(1), payload, a)
    got = cc.ArtifactCache(tmp_path / "c").get(_k(1), env=PERM)[0]
    assert cc._exact(got, payload)
    if isinstance(payload, np.ndarray):
        assert got.dtype == payload.dtype and (got == payload).all()
    else:
        assert got == payload or (isinstance(payload, float) and np.isnan(payload))


def test_distinct_structures_have_distinct_hashes_and_plain_json_hashes_are_unchanged():
    assert cc._payload_hash({1: "a"}) != cc._payload_hash({"1": "a"}) and cc._payload_hash((1, 2)) != cc._payload_hash([1, 2])
    import hashlib
    old = "artifact-v1:" + hashlib.sha256(("cache-payload/v1\n" + json.dumps({"a": [1, 2.5, None, "x"]}, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)).encode("ascii")).hexdigest()
    assert cc._payload_hash({"a": [1, 2.5, None, "x"]}) == old


@pytest.mark.parametrize("bad", [object(), {1, 2}, pd.DataFrame({"a": [1]}), float("nan"), lambda: 1, np.array(["a"]), 10 ** 400 * 1.0 if False else float("inf")])
def test_a_payload_that_cannot_round_trip_is_refused(tmp_path, bad):
    c = cc.ArtifactCache(tmp_path / "c")
    with pytest.raises(cc.CacheRefusal):
        c.put(_k(1), bad, judge("n", "data.snapshot", [], "artifact-v1:" + "0" * 64, None, env=PERM)[1])
    assert len(c) == 0


def test_the_ledger_check_is_mandatory_for_a_formal_entry_in_memory_and_on_disk(tmp_path):
    for root in (None, tmp_path / "c"):
        c = cc.ArtifactCache(root)
        a = formal_artifact({"w": 1})
        with pytest.raises(cc.CacheRefusal, match="ledger"):
            c.put(_k(1), {"w": 1}, a)
        c.put(_k(1), {"w": 1}, a, holdout_ledger=LEDGER, assets=["AAPL"], window=("2020-01-01T00:00:00Z", "2020-12-31T00:00:00Z"))
        with pytest.raises(cc.CacheRefusal, match="ledger"):
            c.get(_k(1), env=ENF)
        assert c.get(_k(1), env=ENF, holdout_ledger=LEDGER)[0] == {"w": 1}


def test_an_exec_v3_key_is_accepted_and_a_foreign_scheme_is_still_not_a_key(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    a = judge("n", "data.snapshot", [], cc._payload_hash({"w": 1}), None, env=PERM)[1]
    k3 = "exec-v3:" + "1" * 64
    c.put(k3, {"w": 1}, a)
    assert c.get(k3, env=PERM)[0] == {"w": 1}
    with pytest.raises(iv.IdentityError):
        c.put("dag-v2:" + "1" * 64, {"w": 1}, a)


# ------------------------------------------------------------------------------------------------------------------ N1
@pytest.mark.parametrize("created", ["2026-12-24T00:00:00", "2026-12-24", "", "now", 5, True, None, float("nan"), "2026-12-24T00:00:00+25:00"])
def test_the_contract_adapter_refuses_a_naive_or_bad_creation_time(created):
    from src.research import contracts as C
    root, ident, _ = real_record()
    m = _formal_manifest(root, ident)
    with pytest.raises(C.ContractError):
        mf.to_experiment_manifest_contract(m, created=created, evidence_kind="simulated", source="simulated")
    em = mf.to_experiment_manifest_contract(m, created="2026-12-24T00:00:00Z", evidence_kind="simulated", source="simulated")
    assert em.experiment_id == m["manifest_id"]


# ------------------------------------------------------------------------------------------------------------------ R1
def test_judge_alone_fails_closed_for_a_gated_policy_by_argument_and_by_component():
    for kw in (dict(policy_id=POL), {}):                                           # the component declares the policy: omitting policy_id is no bypass
        v, a = judge("n", "forecast.ml_neural", [], "h", "formal", env=ENF, **kw)
        assert v.final_verdict == "refused" and a is None and any("judge_benchmarked" in r for r in v.reasons)
    v, a = judge("n", "forecast.ml_neural", [], "h", "exploratory", env=PERM)
    assert v.final_verdict == "run_exploratory" and v.seal is None                 # exploratory is unaffected and unsealed


def test_a_formal_verdict_is_sealed_and_a_rewritten_one_does_not_verify():
    root, ident, _ = real_record()
    vs, arts = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    assert {n: v.final_verdict for n, v in vs.items()} == {"snap": "run_unclaimed", "feat": "run_unclaimed", "fc": "run_formal", "pf": "run_formal"}
    assert all(verify_verdict_seal(vs[n]) for n in ("fc", "pf")) and vs["snap"].seal is None
    forged = dataclasses.replace(vs["fc"], reasons=vs["fc"].reasons + ("x",))
    assert not verify_verdict_seal(forged) and not verify_verdict_seal(dataclasses.replace(vs["fc"], seal="0" * 64)) and not verify_verdict_seal(dataclasses.replace(vs["fc"], seal=None))
    assert vs["fc"].as_dict()["seal"] == vs["fc"].seal and "seal" not in vs["fc"].content_dict()


def _formal_manifest(root, ident, **kw):
    vs, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    return mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, **{**KW, **{"data_vintage": {"prices": "point_in_time"}, **kw}})


def test_a_formal_manifest_refuses_a_forged_verdict_even_with_a_record_note():
    root, ident, _ = real_record()
    vs, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    ex, _ = judge("fc", "forecast.ml_neural", [], "p3", "exploratory", env=PERM)
    forged = dataclasses.replace(ex, final_verdict="run_formal", environment_restrictions=ENF.as_dict(), label=inh.Label("formal", True, (), (), "claim_bearing_artifact"), reasons=("benchmark record x of policy y: passed",))
    with pytest.raises(iv.IdentityError, match="seal"):
        mf.build_manifest(canon("formal"), {**vs, "fc": forged}, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
    assert mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)["manifest_id"].startswith("manifest-v1:")


def test_without_a_durable_key_a_formal_verdict_is_refused_not_left_unsealed(monkeypatch):
    from src.ml.deep import integrity
    monkeypatch.setattr(integrity, "durable_key", lambda: (_ for _ in ()).throw(integrity.KeyUnavailable("no key")))
    root, ident, _ = real_record()
    vs, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    assert vs["fc"].final_verdict == "refused" and any("sealed" in r for r in vs["fc"].reasons) and vs["pf"].refused
    with pytest.raises(VerdictSealError):
        seal_verdict(judge("n", "data.snapshot", [], "h", None, env=ENF)[0])
    assert not verify_verdict_seal(judge("n", "data.snapshot", [], "h", None, env=ENF)[0])


def test_the_verdict_walk_uses_the_record_path_and_refuses_descendants_of_a_refused_node():
    vs, arts = judge_spec(canon("formal"), payload_hashes=HASHES, env=ENF)                                   # no record
    assert vs["fc"].refused and vs["pf"].refused and arts["fc"] is None and "refused" in vs["pf"].reasons[0]
    vs, _ = judge_spec(canon("exploratory"), payload_hashes=HASHES, env=PERM)
    assert vs["fc"].final_verdict == "run_exploratory" and vs["pf"].final_verdict == "run_exploratory"
    with pytest.raises(KeyError):
        judge_spec(canon("exploratory"), payload_hashes={"snap": "x"}, env=PERM)
    root, ident, _ = real_record(spec={"model": "gru", "seed": 1})
    vs, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)       # a gru record never authorises the lstm node
    assert vs["fc"].refused


# ------------------------------------------------------------------------------------------------------------------ P24.08.01 vintage
def _store(tmp_path):
    from src.dataplatform.revisions import RevisionStore
    s = RevisionStore(str(tmp_path / "raw"), "ecb", "euro_fx_reference_rates")
    tb.strict_append(s, "x", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.0, received_at="2024-01-03T01:00:00Z")
    tb.strict_append(s, "x", "2024-01-02T00:00:00Z", "2024-02-03T00:00:00Z", 2.0, received_at="2024-02-03T01:00:00Z")
    return s


def test_the_vintage_is_derived_from_the_read_not_typed_by_the_caller(tmp_path):
    s = _store(tmp_path)
    rows, r = tb.read_revisions(s, "point_in_time", known_at="2024-01-10T00:00:00Z")
    assert [x.value for x in rows] == [1.0] and r["vintage"] == "point_in_time" and r["rows"] == 1
    rows, r = tb.read_revisions(s, "latest_vintage")
    assert [x.value for x in rows] == [2.0] and r["vintage"] == "latest_vintage"
    rows, r = tb.read_revisions(s, "first_release")
    assert [x.value for x in rows] == [1.0] and r["vintage"] == "first_release"
    for bad in (dict(mode="point_in_time"), dict(mode="latest_vintage", known_at="2024-01-10T00:00:00Z"), dict(mode="x"), dict(mode="point_in_time", known_at="2024-01-10")):
        with pytest.raises(Exception) as ei:
            tb.read_revisions(s, **bad)
        assert isinstance(ei.value, ValueError)


def test_receipts_label_the_manifest_and_a_hand_typed_receipt_is_refused(tmp_path):
    s = _store(tmp_path)
    root, ident, _ = real_record()
    _, latest = tb.read_revisions(s, "latest_vintage")
    m = mf.build_manifest(canon("exploratory"), judge_spec(canon("exploratory"), payload_hashes=HASHES, env=PERM)[0], research_tier="exploratory", env=PERM, vintage_receipts={"prices": latest}, **{k: v for k, v in KW.items()})
    assert m["data_vintage"]["labels"] == ["revised-data"] and m["vintage_provenance"]["source"] == "store_receipt"
    vsf, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    with pytest.raises(iv.IdentityError, match="revised-data"):
        mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": latest}, **KW)
    with pytest.raises(vintage.VintageError):
        mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": {"vintage": "point_in_time"}}, **KW)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": latest}, data_vintage={"prices": "point_in_time"}, **KW)
    _, pit = tb.read_revisions(s, "point_in_time", known_at="2024-01-10T00:00:00Z")
    ok = mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": pit}, **KW)
    assert ok["data_vintage"]["labels"] == [] and ok["vintage_provenance"]["source"] == "store_receipt"


def test_a_formal_manifest_refuses_an_unspecified_vintage_and_an_exploratory_one_labels_it():
    root, ident, _ = real_record()
    vsf, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    for kw in ({}, {"data_vintage": {"prices": "unspecified"}}):
        with pytest.raises(iv.IdentityError, match="vintage-unspecified"):
            mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, **KW, **kw)
    m = mf.build_manifest(canon("exploratory"), judge_spec(canon("exploratory"), payload_hashes=HASHES, env=PERM)[0], research_tier="exploratory", env=PERM, **KW)
    assert m["data_vintage"]["labels"] == ["vintage-unspecified"] and m["vintage_provenance"]["source"] == "unstated"


def test_the_vintage_is_part_of_the_execution_identity_v3_and_v2_is_unchanged():
    root, ident, _ = real_record()
    vs, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    a = mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
    b = mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "first_release"}, **KW)
    assert a["identities"]["execution_identity"] == b["identities"]["execution_identity"]                       # exec-v2 is not reinterpreted
    assert a["vintage_provenance"]["execution_identity_v3"] != b["vintage_provenance"]["execution_identity_v3"]
    assert a["vintage_provenance"]["execution_identity_v3"].startswith("exec-v3:") and iv.parse_identity(a["vintage_provenance"]["execution_identity_v3"])[0] == "exec-v3"
    with pytest.raises(iv.IdentityError):
        iv.execution_identity_v3(data_vintage={}, semantic_hash=a["identities"]["semantic_spec_hash"], dataset_hashes=DS, code_revision="a", dependency_versions={"n": "1"}, seed=1, research_tier="formal",
                                 policy_version=1, effective_policy={"e": 1})


# ------------------------------------------------------------------------------------------------------------------ corrected equivalents of older controls
def test_corrected_judge_with_a_record_is_the_only_formal_path_for_a_gated_node():
    root, ident, _ = real_record()
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], "h", "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    assert v.final_verdict == "run_formal" and a is not None and verify_verdict_seal(v) and any(r.startswith("benchmark record ") for r in v.reasons)
    assert judge("fc", "forecast.ml_neural", [], "h", "formal", policy_id=POL, env=ENF)[0].refused
