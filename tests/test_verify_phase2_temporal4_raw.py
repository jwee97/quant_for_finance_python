"""INDEPENDENT VERIFICATION round 4 (temporal v3 round-4 fixes), raw-store schema migration (P24.11.01). The verifier wrote none of the code. Synthetic bodies only; no network."""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import pytest

from src.dataplatform import rawstore as rs


def _store(tmp_path):
    st = rs.RawStore(tmp_path / "raw")
    r = st.put(b'{"a": 1}', provider="ecb", dataset="euro_fx_reference_rates", endpoint="sim://x", retrieved_at="2024-01-02T00:00:00Z")
    return st, r


def _file(st, fid):
    return Path(st.root) / "fetches" / f"{fid}.json"


def _reseal(f, mutate):
    d = json.loads(f.read_text())
    mutate(d)
    body = {k: v for k, v in d.items() if k != "record_sha256"}
    d["record_sha256"] = rs.sha256_hex(rs._canon(body).encode())
    f.write_text(json.dumps(d))
    return d


def _v0(f):
    """Rewrite a stored record as a genuine schema-0 file: no schema key, no temporal key, honest re-seal."""
    def m(d):
        d.pop("schema", None)
        d.pop("temporal", None)
    return _reseal(f, m)


BAD = [99, 2, 10**30, -1, -(10**30), 1.0, 0.0, 1.5, True, False, "1", "0", "", None, [1], {"v": 1}, float("inf")]


@pytest.mark.parametrize("bad", [b for b in BAD if not isinstance(b, float) or b == b])
def test_a_forged_schema_value_is_refused_by_name_never_returned(tmp_path, bad):
    st, r = _store(tmp_path)
    f = _file(st, r.fetch_id)
    d = json.loads(f.read_text())
    d["schema"] = bad
    body = {k: v for k, v in d.items() if k != "record_sha256"}
    try:
        d["record_sha256"] = rs.sha256_hex(rs._canon(body).encode())
    except Exception:
        pytest.skip("not sealable")
    f.write_text(json.dumps(d))
    with pytest.raises(rs.RawStoreSchemaError):
        st.record(r.fetch_id)
    with pytest.raises(rs.RawStoreError):
        st.records()
    a = st.audit()
    assert not a["ok"] if "ok" in a else True
    kinds = [p["kind"] for p in a.get("problems", a.get("findings", []))]
    assert "record_schema" in kinds, a


def test_a_schema_error_is_a_RawStoreError_subclass_and_not_a_corruption(tmp_path):
    assert issubclass(rs.RawStoreSchemaError, rs.RawStoreError) and not issubclass(rs.RawStoreSchemaError, rs.RawStoreCorruption)


def test_schema_zero_file_loads_as_a_current_view_and_the_stored_bytes_are_never_rewritten(tmp_path):
    st, r = _store(tmp_path)
    f = _file(st, r.fetch_id)
    _v0(f)
    before = f.read_bytes()
    rec = st.record(r.fetch_id)
    rec2 = st.record(r.fetch_id)
    recs = st.records()
    a = st.audit()
    assert f.read_bytes() == before and hashlib.sha256(before).hexdigest()                    # not rewritten by record / records / audit
    assert rec.schema == rs.SCHEMA == 1 and rec.temporal is None and rec == rec2 and recs == [rec]
    assert rec.sha256 == r.sha256 and rec.provider == r.provider and rec.record_sha256 != ""
    assert "schema" not in json.loads(f.read_bytes())
    assert not any(p["kind"] in ("record_schema", "record_corrupt") for p in a.get("problems", a.get("findings", []))), a


def test_explicit_schema_zero_equals_missing_schema_and_migrating_twice_equals_once(tmp_path):
    d = {"fetch_id": "x", "provider": "p"}
    m1 = rs.migrate_record(dict(d))
    assert m1["schema"] == 1 and m1["temporal"] is None
    assert rs.migrate_record(dict(m1)) == m1                                           # idempotent at the current schema
    d0 = dict(d, schema=0)
    assert rs.migrate_record(dict(d0)) == m1
    snap = dict(d0)
    rs.migrate_record(d0)
    assert d0 == snap                                                                    # the migration is pure: the input mapping is not mutated


def test_a_v0_record_that_already_carries_temporal_keeps_it(tmp_path):
    out = rs.migrate_record({"temporal": {"event_time": "x"}})
    assert out["temporal"] == {"event_time": "x"}


def test_schema_in_a_nested_position_does_not_influence_the_version(tmp_path):
    st, r = _store(tmp_path)
    f = _file(st, r.fetch_id)

    def m(d):
        d["params"] = {"schema": 99, "nested": {"schema": 99}}
        d["licence_ref"] = dict(d["licence_ref"], schema=99)
    _reseal(f, m)
    rec = st.record(r.fetch_id)
    assert rec.schema == 1 and rec.params["schema"] == 99                              # nested value is data, the top level decides


def test_an_unknown_extra_top_level_field_is_refused_not_silently_accepted(tmp_path):
    st, r = _store(tmp_path)
    f = _file(st, r.fetch_id)
    _reseal(f, lambda d: d.__setitem__("smuggled", 1))
    with pytest.raises((rs.RawStoreError, TypeError)):
        st.record(r.fetch_id)
    a = st.audit()                                                                       # audit never raises
    assert isinstance(a, dict)


def test_a_replayed_future_record_file_copied_under_another_id_is_corrupt_not_schema(tmp_path):
    st, r = _store(tmp_path)
    f = _file(st, r.fetch_id)
    other = f.parent / ("f" * 64 + ".json")
    other.write_bytes(f.read_bytes())
    with pytest.raises(rs.RawStoreCorruption):
        st.record(other.stem)


def test_a_huge_schema_integer_is_refused_without_error_other_than_the_named_one(tmp_path):
    with pytest.raises(rs.RawStoreSchemaError):
        rs.migrate_record({"schema": 10**4000})
    with pytest.raises(rs.RawStoreSchemaError):
        rs.migrate_record({"schema": float("nan")})
    with pytest.raises(rs.RawStoreSchemaError):
        rs.migrate_record({"schema": float("-inf")})


def test_an_unmigratable_registered_gap_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(rs, "SCHEMA", 3)
    monkeypatch.setattr(rs, "MIGRATIONS", {0: rs._migrate_v0})                         # 1 -> 2 -> 3 missing
    with pytest.raises(rs.RawStoreSchemaError):
        rs.migrate_record({"schema": 1})


@pytest.mark.xfail(strict=True, reason="PIN T4-M1 (minor, registry-author-only): migrate_record has no progress guard; a registered migration that returns the same schema loops forever. Not reachable from file content (a stored schema selects a registered migration, it cannot register one); a guard 'new version must be greater' is one line")
def test_a_migration_that_does_not_advance_the_version_cannot_loop_forever(monkeypatch):
    monkeypatch.setattr(rs, "SCHEMA", 2)
    monkeypatch.setattr(rs, "MIGRATIONS", {0: lambda d: dict(d, schema=0), 1: lambda d: dict(d, schema=2)})
    import signal

    def boom(*a):
        raise TimeoutError("migrate_record did not terminate")
    signal.signal(signal.SIGALRM, boom)
    signal.alarm(5)
    try:
        with pytest.raises((rs.RawStoreSchemaError, TimeoutError)) as e:
            rs.migrate_record({})
    finally:
        signal.alarm(0)
    assert not isinstance(e.value, TimeoutError), "a non-advancing migration loops forever (no guard)"


def test_concurrent_record_reads_and_puts_are_consistent(tmp_path):
    st, r = _store(tmp_path)
    errs, got = [], []

    def reader():
        for _ in range(40):
            try:
                got.append(st.record(r.fetch_id).schema)
            except Exception as e:                                                       # pragma: no cover
                errs.append(repr(e))

    def writer(i):
        for j in range(5):
            try:
                st.put(f'{{"a": {i}{j}}}'.encode(), provider="ecb", dataset="euro_fx_reference_rates", endpoint="sim://x", retrieved_at="2024-01-02T00:00:00Z")
            except Exception as e:                                                       # pragma: no cover
                errs.append(repr(e))
    ts = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=writer, args=(i,)) for i in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and set(got) == {1}
    assert all(x.schema == 1 for x in st.records())


def test_audit_reports_record_schema_for_a_future_record_and_stays_clean_otherwise(tmp_path):
    st, r = _store(tmp_path)
    clean = st.audit()
    assert not [p for p in clean.get("problems", clean.get("findings", []))]
    _reseal(_file(st, r.fetch_id), lambda d: d.__setitem__("schema", 7))
    a = st.audit()
    kinds = [p["kind"] for p in a.get("problems", a.get("findings", []))]
    assert kinds.count("record_schema") == 1 and not any(k == "record_corrupt" for k in kinds), a


def test_a_future_record_blocks_records_listing_it_is_not_skipped(tmp_path):
    st, r = _store(tmp_path)
    r2 = st.put(b'{"b": 2}', provider="ecb", dataset="euro_fx_reference_rates", endpoint="sim://y", retrieved_at="2024-01-03T00:00:00Z")
    _reseal(_file(st, r2.fetch_id), lambda d: d.__setitem__("schema", 7))
    with pytest.raises(rs.RawStoreSchemaError):
        st.records()


@pytest.mark.xfail(strict=True, reason="PIN T4-R1 (P24.11.01 audit coverage / named errors): a CURRENT-schema fetch record that carries an unknown top-level field (honestly re-sealed, e.g. written by a newer writer that forgot to bump 'schema') makes record() / records() raise a raw "
                                       "TypeError from FetchRecord(**data), not a named RawStoreError, and audit() (documented 'NEVER raises', reads every record) reports NO finding for it: the audit says clean while the store cannot be read. Expected: a named "
                                       "RawStoreSchemaError and a 'record_schema' (or record_malformed) finding")
def test_pin_an_unknown_field_in_a_current_schema_record_is_a_named_error_and_an_audit_finding(tmp_path):
    st, r = _store(tmp_path)
    _reseal(_file(st, r.fetch_id), lambda d: d.__setitem__("smuggled", 1))
    with pytest.raises(rs.RawStoreError):
        st.record(r.fetch_id)
    a = st.audit()
    assert [p for p in a.get("problems", a.get("findings", []))], "audit reports the store clean although a record cannot be loaded"
