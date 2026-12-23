"""Revision chains and as-of retrieval (P24.02.02, P24.08.01). Synthetic fixtures only: planted revision sequences, a planted split re-adjustment through a real ``MarketStore`` in a temp directory.
No network, no provider, no vintage data (P24.08.02 stays Blocked)."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.dataplatform import registry as R
from src.dataplatform.revisions import (RevisionCorruption, RevisionError, RevisionStore, bar_series_key, capture_market_bars, read_parquet, sync_market_bars)

ROOT = Path(__file__).resolve().parents[1]
SIM = ("simulated", "fundamentals")
PROFILE = settings(max_examples=40, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket, "create_connection", refuse)


def store(tmp_path, name="raw"):
    return RevisionStore(tmp_path / name, *SIM)


def snapshot_files(root: Path) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------------------------------------------- planted sequence
def planted(s):
    s.append("gdp", "2026-01-01", "2026-02-01", 100.0)                    # first release
    s.append("gdp", "2026-01-01", "2026-03-01", 101.5)                    # revision 1
    s.append("gdp", "2026-01-01", "2026-04-15", 99.0)                     # revision 2
    s.append("gdp", "2026-02-01", "2026-03-01", 50.0)


def test_as_of_equals_latest_vintage_at_every_known_time(tmp_path):
    s = store(tmp_path)
    planted(s)
    cases = [("2026-01-31", None), ("2026-02-01", 100.0), ("2026-02-28T23:59:59.999", 100.0), ("2026-03-01", 101.5), ("2026-04-14", 101.5), ("2026-04-15", 99.0), ("2030-01-01", 99.0)]
    for t, want in cases:
        got = [r.value for r in s.as_of(t, "gdp", valid_to="2026-01-01")]
        assert got == ([] if want is None else [want]), t
    assert [r.value for r in s.as_of("2026-03-01", "gdp")] == [101.5, 50.0]


def test_first_release_and_latest_are_both_retrievable(tmp_path):
    s = store(tmp_path)
    planted(s)
    assert [(r.value, r.seq) for r in s.first_release("gdp")] == [(100.0, 0), (50.0, 0)]
    assert [(r.value, r.seq) for r in s.latest("gdp")] == [(99.0, 2), (50.0, 0)]
    assert [r.value for r in s.history("gdp", "2026-01-01")] == [100.0, 101.5, 99.0]
    assert s.first_release("gdp", known_at="2026-02-15")[0].value == 100.0 and len(s.first_release("gdp", known_at="2026-02-15")) == 1


def test_a_revision_is_invisible_before_its_own_known_time(tmp_path):
    s = store(tmp_path)
    planted(s)
    assert s.as_of("2026-02-28T23:59:59.999")[0].value == 100.0
    assert s.as_of("2026-03-01T00:00:00.000")[0].value == 101.5


def test_delayed_publication_value_invisible_between_event_and_known_time(tmp_path):
    s = store(tmp_path)
    s.append("cpi", "2026-01-01", "2026-01-20", 3.1)                      # period starts 2026-01-01, published 2026-01-20
    assert s.as_of("2026-01-10") == [] and s.as_of("2026-01-19T23:59:59.999") == []
    assert s.as_of("2026-01-20")[0].value == 3.1


def test_frame_has_a_revision_column_and_flat_dict_values(tmp_path):
    s = store(tmp_path)
    s.append("bar", "2026-01-02", "2026-01-03", {"open": 1.0, "close": 2.0})
    s.append("bar", "2026-01-02", "2026-01-09", {"open": 1.0, "close": 2.5})
    df = s.to_frame(s.as_of("2026-01-09"))
    assert list(df["revision"]) == [1] and list(df["close"]) == [2.5]
    assert s.to_frame(s.as_of("2020-01-01")).empty


# ---------------------------------------------------------------------------------------------------------------- immutability
def test_later_appends_never_change_earlier_records(tmp_path):
    s = store(tmp_path)
    s.append("x", "2026-01-01", "2026-01-02", 1.0)
    before = snapshot_files(s.root)
    s.append("x", "2026-01-01", "2026-01-05", 2.0)
    s.append("y", "2026-01-01", "2026-01-05", 3.0)
    after = snapshot_files(s.root)
    assert all(after[k] == v for k, v in before.items())                  # every earlier file is byte-identical
    assert len(after) > len(before)
    assert s.audit()["ok"]


def test_records_are_chained_by_hash(tmp_path):
    s = store(tmp_path)
    planted(s)
    h = s.history("gdp", "2026-01-01")
    assert h[0].prev is None and h[1].prev == h[0].body_sha256 and h[2].prev == h[1].body_sha256


def test_identical_reappend_is_idempotent_and_equal_known_time_ties_go_to_the_later_append(tmp_path):
    s = store(tmp_path)
    a = s.append("x", "2026-01-01", "2026-01-02", 1.0)
    assert s.append("x", "2026-01-01", "2026-01-02", 1.0) == a and s.count() == 1
    s.append("x", "2026-01-01", "2026-01-02", 2.0)                        # same known_time, other value: a new revision, the later append wins the tie
    assert s.count() == 2 and s.as_of("2026-01-02")[0].value == 2.0 and s.as_of("2026-01-02")[0].seq == 1


@pytest.mark.parametrize("args,message", [
    (("x", "2026-01-02", "2026-01-01", 1.0), "precedes valid_time"),
    (("x", "2026-01-01", "2026-01-02", float("nan")), "non-finite"),
    (("x", "2026-01-01", "2026-01-02", float("inf")), "non-finite"),
    (("x", "2026-01-01", "2026-01-02", [1]), "flat dict"),
    (("", "2026-01-01", "2026-01-02", 1.0), "non-empty"),
    (("x", 20260101, "2026-01-02", 1.0), "number"),
    (("x", "2026-01-01", "now", 1.0), "now"),
    (("x", "2026-01-01", "2026-01-02T00:00:00.0005", 1.0), "sub-millisecond"),
    (("x", "2026-01-01", "10:30", 1.0), "year"),
])
def test_invalid_input_is_refused_and_nothing_is_written(tmp_path, args, message):
    s = store(tmp_path)
    with pytest.raises((RevisionError, ValueError), match=message):
        s.append(*args)
    assert s.count() == 0 and not (s.root / "fetches").exists()


def test_backdated_revision_is_refused(tmp_path):
    s = store(tmp_path)
    s.append("x", "2026-01-01", "2026-03-01", 1.0)
    with pytest.raises(RevisionError, match="back-dated"):
        s.append("x", "2026-01-01", "2026-02-01", 2.0)
    assert s.as_of("2026-02-15") == [] and s.count() == 1


def test_unknown_dataset_is_refused(tmp_path):
    with pytest.raises(Exception):
        RevisionStore(tmp_path, "nope", "nothing")


def test_timezone_aware_known_time_is_normalised_to_utc(tmp_path):
    s = store(tmp_path)
    s.append("x", "2026-01-01", "2026-01-02T05:00:00+05:00", 1.0)
    assert s.history("x", "2026-01-01")[0].known_time == "2026-01-02T00:00:00.000Z"


# ---------------------------------------------------------------------------------------------------------------- replay determinism
def test_replay_in_append_order_reproduces_every_as_of_view_and_the_head_digest(tmp_path):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    seq = [("p", "2026-01-01", "2026-01-02", 1.0), ("q", "2026-01-01", "2026-01-03", 5.0), ("p", "2026-01-01", "2026-01-09", 2.0), ("p", "2026-01-08", "2026-01-09", 7.0), ("q", "2026-01-01", "2026-02-01", 6.0)]
    for t in seq:
        a.append(*t)
    for t in seq:
        b.append(*t)
    for t in ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-09", "2026-02-01", "2027-01-01"]:
        assert [(r.series, r.valid_time, r.value, r.seq) for r in a.as_of(t)] == [(r.series, r.valid_time, r.value, r.seq) for r in b.as_of(t)]
    assert a.head_digest() == b.head_digest()
    assert {r.body_sha256 for revs in a.chains().values() for r in revs} == {r.body_sha256 for revs in b.chains().values() for r in revs}


# ---------------------------------------------------------------------------------------------------------------- tamper / audit
def only(s, pattern):
    return sorted(s.root.glob(pattern))


def unlock(p):
    p.chmod(0o644)


def test_audit_is_clean_on_an_untouched_store(tmp_path):
    s = store(tmp_path)
    planted(s)
    r = s.audit()
    assert r["ok"] and r["records"] == 4 and r["chains"] == 2 and r["problems"] == []


def test_a_changed_object_is_detected_by_audit_and_refused_by_reads(tmp_path):
    s = store(tmp_path)
    planted(s)
    obj = s.history("gdp", "2026-01-01")[1]
    p = s.root / "objects" / obj.body_sha256[:2] / obj.body_sha256
    unlock(p)
    p.write_bytes(p.read_bytes().replace(b"101.5", b"999.0"))
    assert not s.audit()["ok"] and "object_corrupt" in {x["kind"] for x in s.audit()["problems"]}
    with pytest.raises(RevisionCorruption):
        s.as_of("2026-03-01")


def test_a_deleted_object_is_detected(tmp_path):
    s = store(tmp_path)
    planted(s)
    obj = s.history("gdp", "2026-01-01")[0]
    p = s.root / "objects" / obj.body_sha256[:2] / obj.body_sha256
    unlock(p)
    p.unlink()
    r = s.audit()
    assert not r["ok"] and {"object_missing", "revision_record_corrupt"} & {x["kind"] for x in r["problems"]}
    with pytest.raises(RevisionCorruption):
        s.history("gdp", "2026-01-01")


def test_a_deleted_fetch_record_is_detected_even_for_the_newest_revision(tmp_path):
    s = store(tmp_path)
    planted(s)
    newest = s.history("gdp", "2026-01-01")[-1]
    p = s.root / "fetches" / f"{newest.fetch_id}.json"
    unlock(p)
    p.unlink()
    r = s.audit()
    assert not r["ok"] and "revision_record_missing" in {x["kind"] for x in r["problems"]}


def test_a_deleted_middle_record_breaks_the_chain(tmp_path):
    s = store(tmp_path)
    planted(s)
    mid = s.history("gdp", "2026-01-01")[1]
    for p in (s.root / "fetches" / f"{mid.fetch_id}.json", s.root / "objects" / mid.body_sha256[:2] / mid.body_sha256):
        unlock(p)
        p.unlink()
    r = s.audit()
    assert not r["ok"] and "revision_chain_broken" in {x["kind"] for x in r["problems"]}
    with pytest.raises(RevisionCorruption):
        s.as_of("2026-05-01")


def test_a_rewritten_fetch_record_is_detected(tmp_path):
    s = store(tmp_path)
    planted(s)
    rev = s.history("gdp", "2026-01-01")[1]
    p = s.root / "fetches" / f"{rev.fetch_id}.json"
    unlock(p)
    d = json.loads(p.read_text())
    d["temporal"]["known_time"] = "2026-01-05T00:00:00.000Z"               # try to make the revision visible earlier
    p.write_text(json.dumps(d))
    r = s.audit()
    assert not r["ok"]
    with pytest.raises(RevisionCorruption):
        s.as_of("2026-01-06")


def test_truncation_of_the_newest_record_with_its_fetch_record_is_caught_by_the_head_digest(tmp_path):
    s = store(tmp_path)
    planted(s)
    head = s.head_digest()
    assert s.audit(expected_head=head)["ok"]
    last = s.history("gdp", "2026-01-01")[-1]
    for p in (s.root / "fetches" / f"{last.fetch_id}.json", s.root / "objects" / last.body_sha256[:2] / last.body_sha256):
        unlock(p)
        p.unlink()
    assert s.audit()["ok"]                                                 # a clean-looking store: only the external digest knows
    r = s.audit(expected_head=head)
    assert not r["ok"] and "head_mismatch" in {x["kind"] for x in r["problems"]}


def test_a_stray_or_temp_file_is_reported(tmp_path):
    s = store(tmp_path)
    planted(s)
    (s.root / "objects" / "ab").mkdir(parents=True, exist_ok=True)
    (s.root / "objects" / "ab" / ".tmp-123").write_text("x")
    assert not s.audit()["ok"]


def test_a_foreign_object_in_the_same_raw_store_is_not_read_as_a_revision(tmp_path):
    s = store(tmp_path)
    planted(s)
    s.raw.put(b'{"plain": "raw response"}', provider=SIM[0], dataset=SIM[1], endpoint="sim://x", retrieved_at="2026-01-01T00:00:00Z")
    assert s.count() == 4 and s.audit()["ok"]


# ---------------------------------------------------------------------------------------------------------------- concurrency
def test_concurrent_threads_are_serialised_without_lost_updates(tmp_path):
    root = tmp_path / "raw"
    errors = []

    def work(i):
        try:
            st_ = RevisionStore(root, *SIM)                                # separate instances: the lock is per root
            for j in range(6):
                st_.append("shared", "2026-01-01", "2026-02-01", float(i * 100 + j))      # same known_time: ties, the order is the append order
                st_.append(f"own{i}", "2026-01-01", f"2026-02-{j + 1:02d}", float(j))
        except Exception as error:   # pragma: no cover
            errors.append(error)
    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    s = RevisionStore(root, *SIM)
    chain = s.history("shared", "2026-01-01")
    assert [r.seq for r in chain] == list(range(24))                       # contiguous: no lost update, no duplicate
    for i in range(4):
        assert [r.value for r in s.history(f"own{i}", "2026-01-01")] == [float(j) for j in range(6)]
    assert s.audit()["ok"]


WORKER = r"""
import sys
from src.dataplatform.revisions import RevisionStore
root, pid = sys.argv[1], int(sys.argv[2])
s = RevisionStore(root, "simulated", "fundamentals")
for j in range(5):
    s.append("shared", "2026-01-01", "2026-02-01", float(pid * 100 + j))
    s.append(f"own{pid}", "2026-01-01", "2026-02-%02d" % (j + 1), float(j))
"""


def test_concurrent_processes_are_serialised_without_lost_updates(tmp_path):
    root = tmp_path / "raw"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "PYTHONPATH": str(ROOT)}
    procs = [subprocess.Popen([sys.executable, "-c", WORKER, str(root), str(i)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for i in range(3)]
    outs = [p.communicate(timeout=180) for p in procs]
    assert [p.returncode for p in procs] == [0, 0, 0], outs
    s = RevisionStore(root, *SIM)
    assert [r.seq for r in s.history("shared", "2026-01-01")] == list(range(15))
    assert all(len(s.history(f"own{i}", "2026-01-01")) == 5 for i in range(3))
    assert s.audit()["ok"]


# ---------------------------------------------------------------------------------------------------------------- hypothesis: reference dict-of-lists model
event = st.tuples(st.sampled_from(["a", "b"]), st.integers(0, 3), st.integers(0, 6), st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False) | st.none())


@PROFILE
@given(st.lists(event, min_size=1, max_size=14), st.lists(st.integers(0, 40), min_size=1, max_size=8))
def test_property_as_of_matches_a_reference_model(events, queries):
    base = pd.Timestamp("2026-01-01")
    model: dict = {}                                                       # (series, valid) -> list of (known day, value), monotone per chain
    with tempfile.TemporaryDirectory() as d:
        s = RevisionStore(Path(d) / "raw", *SIM)
        for series, v, dk, val in events:
            valid = base + pd.Timedelta(days=v)
            known_day = v + dk
            chain = model.setdefault((series, v), [])
            if chain and known_day < chain[-1][0]:
                with pytest.raises(RevisionError):
                    s.append(series, valid, base + pd.Timedelta(days=known_day), val)
                continue
            s.append(series, valid, base + pd.Timedelta(days=known_day), val)
            if not (chain and chain[-1] == (known_day, val)):
                chain.append((known_day, val))
        for q in queries:
            at = base + pd.Timedelta(days=q)
            want = {}
            for (series, v), chain in model.items():
                known = [(i, x) for i, x in enumerate(chain) if x[0] <= q]
                if known:
                    want[(series, (base + pd.Timedelta(days=v)).strftime("%Y-%m-%dT00:00:00.000Z"))] = (known[-1][1][1], known[-1][0])
            got = {(r.series, r.valid_time): (r.value, r.seq) for r in s.as_of(at)}
            assert got == want
        assert s.audit()["ok"]
        first = {(r.series, r.valid_time): r.value for r in s.first_release()}
        assert first == {(sr, (base + pd.Timedelta(days=v)).strftime("%Y-%m-%dT00:00:00.000Z")): ch[0][1] for (sr, v), ch in model.items()}


@PROFILE
@given(st.lists(event, min_size=1, max_size=10))
def test_property_replay_gives_the_same_head_digest(events):
    base = pd.Timestamp("2026-01-01")
    with tempfile.TemporaryDirectory() as d:
        a, b = RevisionStore(Path(d) / "a", *SIM), RevisionStore(Path(d) / "b", *SIM)
        for st_ in (a, b):
            for series, v, dk, val in events:
                try:
                    st_.append(series, base + pd.Timedelta(days=v), base + pd.Timedelta(days=v + dk), val)
                except RevisionError:
                    pass
        assert a.head_digest() == b.head_digest()


# ---------------------------------------------------------------------------------------------------------------- parquet
def test_parquet_export_manifest_checksum_and_schema_evolution(tmp_path):
    s = store(tmp_path)
    s.append("bar", "2026-01-02", "2026-01-03", {"open": 1.0, "close": 2.0})
    s.append("bar", "2026-01-02", "2026-01-09", {"open": 1.0, "close": 2.5})
    m1 = s.export_parquet(tmp_path / "out" / "v1.parquet")
    df1 = read_parquet(tmp_path / "out" / "v1.parquet")
    assert m1["rows"] == 2 and list(df1["v.close"]) == [2.0, 2.5] and list(df1["seq"]) == [0, 1]
    s.append("bar", "2026-01-02", "2026-02-01", {"open": 1.0, "close": 2.5, "vwap": 2.2})     # a new field appears
    m2 = s.export_parquet(tmp_path / "out" / "v2.parquet")
    df2 = read_parquet(tmp_path / "out" / "v2.parquet")
    assert "v.vwap" in m2["columns"] and "v.vwap" not in m1["columns"]
    assert df2["v.vwap"].isna().tolist() == [True, True, False]               # older rows null, not rewritten
    assert read_parquet(tmp_path / "out" / "v1.parquet")["v.close"].tolist() == [2.0, 2.5]    # the older file is still readable
    assert m2["head_digest"] == s.head_digest() and m1["head_digest"] != m2["head_digest"]


def test_parquet_tamper_and_missing_manifest_are_refused(tmp_path):
    s = store(tmp_path)
    planted(s)
    p = tmp_path / "o.parquet"
    s.export_parquet(p)
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    p.write_bytes(bytes(raw))
    with pytest.raises(RevisionCorruption, match="checksum"):
        read_parquet(p)
    Path(str(p) + ".manifest.json").unlink()
    with pytest.raises(RevisionCorruption, match="manifest"):
        read_parquet(p)


def test_parquet_export_of_a_quarantined_dataset_is_refused_by_the_licence_gate(tmp_path):
    s = RevisionStore(tmp_path / "raw", "massive", "stocks_bars")
    s.append("x", "2026-01-02", "2026-01-03", 1.0)
    assert R.quarantined("massive", "stocks_bars")
    with pytest.raises(R.LicenceError):
        s.export_parquet(tmp_path / "o.parquet")
    assert not (tmp_path / "o.parquet").exists()


# ---------------------------------------------------------------------------------------------------------------- MarketStore capture (no MarketStore edit)
KEY = ("massive", "stocks", "TEST", "day", 1, True)


def frame(closes: dict) -> pd.DataFrame:
    idx = pd.DatetimeIndex(list(closes), name="date")
    c = pd.Series(list(closes.values()), index=idx)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1000.0}, index=idx)


@pytest.fixture
def clock(monkeypatch):
    from src.marketdata import storage
    state = {"t": "2026-03-01T10:00:00Z"}
    monkeypatch.setattr(storage, "now", lambda: state["t"])
    return state


def test_upsert_overwrite_is_captured_as_both_values_and_as_of_picks_each(tmp_path, clock):
    from src.marketdata.storage import MarketStore
    ms = MarketStore(tmp_path)
    rv = RevisionStore(tmp_path / "rev", "massive", "stocks_bars")
    r1 = capture_market_bars(rv, ms, KEY, frame({"2026-01-02": 100.0, "2026-01-05": 101.0}))
    assert r1["upsert"]["added"] == 2 and r1["first_releases_recorded"] == 2
    clock["t"] = "2026-06-01T10:00:00Z"                                    # a re-download: a split re-adjusts history
    r2 = capture_market_bars(rv, ms, KEY, frame({"2026-01-02": 50.0, "2026-01-05": 50.5, "2026-01-06": 51.0}))
    assert r2["upsert"]["revised"] == 2 and r2["upsert"]["added"] == 1 and r2["revisions_recorded"] == 2
    s = bar_series_key(KEY)
    assert ms.read_bars(KEY)["close"].tolist() == [50.0, 50.5, 51.0]       # MarketStore overwrote (unchanged behaviour)
    assert [r.value["close"] for r in rv.history(s, "2026-01-02")] == [100.0, 50.0]            # but both values exist in the chain
    before = {r.valid_time[:10]: r.value["close"] for r in rv.as_of("2026-05-31", s)}
    after = {r.valid_time[:10]: r.value["close"] for r in rv.as_of("2026-06-01T10:00:00Z", s)}
    assert before == {"2026-01-02": 100.0, "2026-01-05": 101.0}            # the new bar 01-06 is also unknown before the re-download
    assert after == {"2026-01-02": 50.0, "2026-01-05": 50.5, "2026-01-06": 51.0}
    assert rv.count() == 5 and rv.audit()["ok"]
    versions = ms.series_info(KEY)["version"]
    assert versions == 2                                                   # the MarketStore version log counts agree: two syncs


def test_capture_of_a_resync_without_changes_adds_nothing(tmp_path, clock):
    from src.marketdata.storage import MarketStore
    ms = MarketStore(tmp_path)
    rv = RevisionStore(tmp_path / "rev", "massive", "stocks_bars")
    capture_market_bars(rv, ms, KEY, frame({"2026-01-02": 100.0}))
    clock["t"] = "2026-07-01T10:00:00Z"
    r = capture_market_bars(rv, ms, KEY, frame({"2026-01-02": 100.0}))
    assert r["revisions_recorded"] == 0 and r["baseline_recorded"] == 0 and rv.count() == 1


def test_bars_already_in_the_store_get_their_own_fetched_at_as_baseline(tmp_path, clock):
    from src.marketdata.storage import MarketStore
    ms = MarketStore(tmp_path)
    ms.upsert_bars(KEY, frame({"2026-01-02": 100.0}))                      # stored before any capture existed
    clock["t"] = "2026-06-01T10:00:00Z"
    rv = RevisionStore(tmp_path / "rev", "massive", "stocks_bars")
    r = capture_market_bars(rv, ms, KEY, frame({"2026-01-02": 90.0}))
    s = bar_series_key(KEY)
    h = rv.history(s, "2026-01-02")
    assert r["baseline_recorded"] == 1 and [x.value["close"] for x in h] == [100.0, 90.0]
    assert h[0].known_time == "2026-03-01T10:00:00.000Z" and h[1].known_time == "2026-06-01T10:00:00.000Z"


def test_sync_is_read_only_for_the_market_store_database(tmp_path, clock):
    from src.marketdata.storage import MarketStore
    ms = MarketStore(tmp_path)
    ms.upsert_bars(KEY, frame({"2026-01-02": 100.0}))
    rv = RevisionStore(tmp_path / "rev", "massive", "stocks_bars")
    info0, bars0 = ms.series_info(KEY), ms.read_bars(KEY)
    sync_market_bars(rv, ms, KEY)
    sync_market_bars(rv, ms, KEY)
    assert rv.count() == 1                                                 # second sync idempotent
    assert ms.series_info(KEY) == info0 and ms.read_bars(KEY).equals(bars0)      # MarketStore state and version log untouched


def test_revisions_module_has_no_marketdata_or_research_import():
    text = (ROOT / "src" / "dataplatform" / "revisions.py").read_text()
    assert "import marketdata" not in text and "from ..marketdata" not in text and "from ..research" not in text and "src.marketdata" not in text.replace('``marketdata.storage.MarketStore``', "")
