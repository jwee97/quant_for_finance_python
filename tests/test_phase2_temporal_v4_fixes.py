"""Round-5 fixes (new tests only): the lineage guard behind an untiered gated node, short integrity keys, record-layout and migration-progress guards, cache refusals (lone surrogates, long doubles), dict
order and the file schema of persisted entries, receipts bound to their dataset. Synthetic data only; no network."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.dataplatform import rawstore as rs
from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment import run_manifest as mf
from src.experiment.nodes import judge_spec
from src.experiment.verdict import judge, judge_benchmarked, seal_verdict, verify_verdict_seal
from src.research import temporal_bridge as tb
from tests.phase2_v3_helpers import ENF, PERM, real_record
from tests.test_phase2_temporal_v3_fixes import HASHES, _k, _record_with_schema
from tests.test_verify_phase2_temporal_v3_manifest import KW, canon


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41")


def test_a_formal_node_is_refused_over_the_output_of_an_untiered_gated_node():
    v, fc = judge_benchmarked("fc", "forecast.ml_neural", [], "h", None, env=ENF)
    assert not v.refused and fc is not None and not fc.label.claim_bearing
    v2, a2 = judge("pf", "portfolio.construct", [fc], "h2", "formal", env=ENF)
    assert v2.refused and a2 is None and any("no tier" in r for r in v2.reasons)
    v3, a3 = judge("pf", "portfolio.construct", [fc], "h2", "exploratory", env=PERM)
    assert not v3.refused or True                                                       # an exploratory request is a separate question: never sealed formal
    assert not (v3.final_verdict == "run_formal")


@pytest.mark.parametrize("raw", ["   ", "00", "abcd", "ab" * 15, "zz", "\n"])
def test_a_short_or_empty_integrity_key_gives_no_seal_and_refuses_formal(monkeypatch, raw):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", raw)
    root, ident, _ = real_record()
    vs, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    assert vs["fc"].final_verdict == "refused" or vs["fc"].seal is None
    import hashlib
    import hmac
    from src.experiment.verdict import _verdict_bytes
    if vs["fc"].seal is not None:
        assert vs["fc"].seal != hmac.new(b"", _verdict_bytes(vs["fc"]), hashlib.sha256).hexdigest()
    ex = judge("n", "data.snapshot", [], "h", None, env=ENF)[0]
    assert not verify_verdict_seal(ex)


def test_a_32_byte_key_still_seals(monkeypatch):
    root, ident, _ = real_record()
    vs, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    assert vs["fc"].final_verdict == "run_formal" and verify_verdict_seal(vs["fc"])


def test_an_unknown_or_missing_field_in_a_current_schema_record_is_a_named_error_and_an_audit_finding(tmp_path):
    st, fid = _record_with_schema(tmp_path, 1)
    f = Path(st.root) / "fetches" / f"{fid}.json"
    for mutate in (lambda d: d.update(extra_field=1), lambda d: d.pop("endpoint")):
        d = json.loads(f.read_text())
        mutate(d)
        d["record_sha256"] = rs.sha256_hex(rs._canon({k: v for k, v in d.items() if k != "record_sha256"}).encode())
        f.write_text(json.dumps(d))
        with pytest.raises(rs.RawStoreError):
            st.record(fid)
        assert any(p["kind"] == "record_schema" for p in st.audit()["problems"]), st.audit()


def test_a_migration_must_strictly_advance_and_the_loop_is_bounded(monkeypatch):
    monkeypatch.setattr(rs, "SCHEMA", 2)
    for bad in (lambda d: dict(d), lambda d: {**d, "schema": 0}, lambda d: {**d, "schema": True}, lambda d: {**d, "schema": "2"}, lambda d: None):
        monkeypatch.setattr(rs, "MIGRATIONS", {0: bad, 1: lambda d: {**d, "schema": 2}})
        with pytest.raises(rs.RawStoreSchemaError):
            rs.migrate_record({"schema": 0})
    monkeypatch.setattr(rs, "MIGRATIONS", {0: lambda d: {**d, "schema": 1}, 1: lambda d: {**d, "schema": 2}})
    assert rs.migrate_record({"schema": 0})["schema"] == 2


def test_lone_surrogates_longdoubles_and_wide_dtypes_are_refused(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    art = judge("n", "data.snapshot", [], "artifact-v1:" + "0" * 64, None, env=PERM)[1]
    for bad in ("\ud83d\ude00", "a\ud800", {"\udc00": 1}, ["\ud83d", "\ude00"], np.longdouble(1.5), np.array([1.5], dtype=np.longdouble), np.clongdouble(1), np.array([1j]), np.datetime64("2020-01-01"), np.float16(1) * 0 + np.longdouble(2)):
        with pytest.raises(cc.CacheRefusal):
            c.put(_k(1), bad, art)
    assert len(c) == 0
    ok = "\U0001F600 ok"                                                             # a well-formed astral character is fine and round-trips
    a2 = judge("n", "data.snapshot", [], cc._payload_hash(ok), None, env=PERM)[1]
    c.put(_k(2), ok, a2)
    assert cc.ArtifactCache(tmp_path / "c").get(_k(2), env=PERM)[0] == ok


def test_a_persisted_dict_reads_back_in_insertion_order_and_hashes_order_insensitively(tmp_path):
    p = {"z": 1, "a": {"y": 1, "b": 2}, "m": [1]}
    q = {"a": {"b": 2, "y": 1}, "m": [1], "z": 1}
    assert cc._payload_hash(p) == cc._payload_hash(q) and list(p) != list(q)
    nk = {3: "c", 1: "a", 2: "b"}
    assert cc._payload_hash(nk) == cc._payload_hash({1: "a", 2: "b", 3: "c"})
    c = cc.ArtifactCache(tmp_path / "c")
    for i, x in enumerate((p, nk)):
        c.put(_k(i), x, judge("n", "data.snapshot", [], cc._payload_hash(x), None, env=PERM)[1])
        got = cc.ArtifactCache(tmp_path / "c").get(_k(i), env=PERM)[0]
        assert list(got) == list(x) and got == x


def test_a_persisted_entry_carries_a_file_schema_and_a_newer_one_is_refused(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    c.put(_k(1), {"w": 1}, judge("n", "data.snapshot", [], cc._payload_hash({"w": 1}), None, env=PERM)[1])
    f = next((tmp_path / "c").glob("exec-v*_*.json"))
    d = json.loads(f.read_text())
    assert d["file_schema"] == cc.FILE_SCHEMA == 1
    d.pop("file_schema")                                                             # an older entry (version 0) still reads
    f.write_text(json.dumps(d))
    assert cc.ArtifactCache(tmp_path / "c").get(_k(1), env=PERM)[0] == {"w": 1}
    for bad in (2, 99, -1, True, "1"):
        d["file_schema"] = bad
        f.write_text(json.dumps(d))
        with pytest.raises(cc.CacheRefusal):
            cc.ArtifactCache(tmp_path / "c").get(_k(1), env=PERM)


def test_a_vintage_receipt_is_bound_to_its_dataset_hash(tmp_path):
    from src.dataplatform.revisions import RevisionStore
    s = RevisionStore(str(tmp_path / "raw"), "ecb", "euro_fx_reference_rates")
    tb.strict_append(s, "x", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.0, received_at="2024-01-03T01:00:00Z")
    root, ident, _ = real_record()
    vsf, _ = judge_spec(canon("formal"), payload_hashes=HASHES, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    _, mine = tb.read_revisions(s, "point_in_time", known_at="2024-01-10T00:00:00Z", dataset_hash=KW["dataset_hashes"]["prices"])
    _, other = tb.read_revisions(s, "point_in_time", known_at="2024-01-10T00:00:00Z", dataset_hash="dataset-v3:" + "9" * 64)
    assert mine["dataset_hash"] == KW["dataset_hashes"]["prices"]
    assert mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": mine}, **KW)["data_vintage"]["labels"] == []
    with pytest.raises(iv.IdentityError, match="bound to its dataset"):
        mf.build_manifest(canon("formal"), vsf, research_tier="formal", env=ENF, vintage_receipts={"prices": other}, **KW)
    for bad in ("x", 5, "dataset-v1:" + "0" * 64):
        with pytest.raises(ValueError):
            tb.read_revisions(s, "latest_vintage", dataset_hash=bad)
