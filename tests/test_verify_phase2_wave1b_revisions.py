"""Independent verification (wave 1b) of src/dataplatform/revisions.py (ADR-0002; rows P24.08.01, P24.02.02). Attack-oriented; reference model is a plain dict-of-lists written here."""
from __future__ import annotations

import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.dataplatform import registry
from src.dataplatform import revisions as R
from src.dataplatform.revisions import RevisionCorruption, RevisionError, RevisionStore
from src.marketdata.storage import MarketStore

ROOT = Path(__file__).resolve().parents[1]
PROV, DS = "simulated", "fundamentals"                     # redistribution yes (self-generated)
QPROV, QDS = "yahoo", "equity_etf_daily"                   # redistribution no
PROFILE = settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
BASE = pd.Timestamp("2026-01-05T00:00:00Z")


def iso(h: float) -> str:
    return (BASE + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_ino) for p in sorted(root.rglob("*")) if p.is_file()}


def kinds(store) -> set:
    return {p["kind"] for p in store.audit()["problems"]}


# ---------------------------------------------------------------------------------------------------------------- reference model
class Ref:
    """series -> valid -> list of (known_h, value) in append order; as_of = last with known<=t (ties: later append)."""
    def __init__(self):
        self.d: dict = {}

    def add(self, s, v, k, val):
        chain = self.d.setdefault((s, v), [])
        if chain and chain[-1] == (k, val):
            return
        chain.append((k, val))

    def as_of(self, t):
        out = {}
        for key, chain in self.d.items():
            hit = [x for x in chain if x[0] <= t]
            if hit:
                out[key] = hit[-1]
        return out


def build(tmp_path, seed: int, n: int = 60):
    rng = random.Random(seed)
    st_ = RevisionStore(tmp_path / f"r{seed}", PROV, DS)
    ref = Ref()
    heads: dict = {}
    for _ in range(n):
        s = rng.choice(["A", "B"])
        v = rng.randint(0, 5) * 24
        k = max(v, heads.get((s, v), v)) + rng.choice([0, 0, 1, 7, 24])
        heads[(s, v)] = k
        val = rng.choice([1.0, 2.5, -3.25, 100.0, 7])
        st_.append(s, iso(v), iso(k), val)
        ref.add(s, v, k, val)
    return st_, ref


def test_as_of_equals_reference_at_every_known_time_and_first_release_and_latest(tmp_path):
    for seed in range(4):
        st_, ref = build(tmp_path, seed)
        times = sorted({k for ch in ref.d.values() for k, _ in ch} | {-5.0, 1000.0})
        grid = sorted(set(times) | {t + 0.5 for t in times})
        for t in grid:
            got = {(r.series, r.valid_time): r for r in st_.as_of(iso(t))}
            want = ref.as_of(t)
            assert got.keys() == {(s, iso(v)) for (s, v) in want}
            for (s, v), (k, val) in want.items():
                r = got[(s, iso(v))]
                assert r.value == val and r.known_time == iso(k)
        for r in st_.first_release():
            assert r.seq == 0
        first = {(r.series, r.valid_time): r.value for r in st_.first_release()}
        latest = {(r.series, r.valid_time): r.value for r in st_.latest()}
        for (s, v), ch in ref.d.items():
            assert first[(s, iso(v))] == ch[0][1] and latest[(s, iso(v))] == ch[-1][1]
        assert st_.count() == sum(len(c) for c in ref.d.values())
        assert st_.audit()["ok"]


@given(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 30), st.integers(-5, 5)), min_size=1, max_size=14), st.integers(0, 100))
@PROFILE
def test_property_as_of_matches_reference(items, probe):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        s = RevisionStore(Path(d) / "p", PROV, DS)
        ref = Ref()
        head = {}
        for vi, dk, val in items:
            v = vi * 24
            k = max(v, head.get(v, v)) + dk
            head[v] = k
            s.append("S", iso(v), iso(k), float(val))
            ref.add("S", v, k, float(val))
        got = {r.valid_time: r.value for r in s.as_of(iso(probe))}
        assert got == {iso(v): val for (_, v), (k, val) in ref.as_of(probe).items()}


def test_same_known_time_ties_go_to_the_later_append_and_identical_head_is_idempotent(tmp_path):
    s = RevisionStore(tmp_path / "t", PROV, DS)
    a = s.append("S", iso(0), iso(5), 1.0)
    assert s.append("S", iso(0), iso(5), 1.0).body_sha256 == a.body_sha256 and s.count() == 1
    s.append("S", iso(0), iso(5), 2.0)
    assert s.as_of(iso(5))[0].value == 2.0 and s.count() == 2
    assert s.as_of(iso(4.999))== []
    assert [r.value for r in s.history("S", iso(0))] == [1.0, 2.0]


@pytest.mark.parametrize("args", [("S", 10, 5, 1.0), ("S", 0, 0, float("nan")), ("S", 0, 0, float("inf")), ("", 0, 0, 1.0), ("S", 0, 0, [1]), ("S", 0, 0, {"a": {"b": 1}}), ("S", 0, 0, {1: 2})])
def test_refusals(tmp_path, args):
    s = RevisionStore(tmp_path / "x", PROV, DS)
    series, v, k, val = args
    with pytest.raises(RevisionError):
        s.append(series, iso(v), iso(k), val)
    assert s.count() == 0 and s.audit()["ok"]


def test_back_dated_revision_refused_and_sub_millisecond_refused_and_unknown_dataset_refused(tmp_path):
    s = RevisionStore(tmp_path / "x", PROV, DS)
    s.append("S", iso(0), iso(10), 1.0)
    with pytest.raises(RevisionError):
        s.append("S", iso(0), iso(9), 2.0)
    with pytest.raises(RevisionError):
        s.append("S", "2026-01-05T00:00:00.0005Z", iso(11), 2.0)
    with pytest.raises(Exception):
        RevisionStore(tmp_path / "y", "nosuch", "nosuch")
    assert s.count() == 1


def test_time_zone_forms_of_one_instant_address_the_same_chain(tmp_path):
    s = RevisionStore(tmp_path / "x", PROV, DS)
    s.append("S", "2026-01-05T00:00:00Z", "2026-01-05T06:00:00Z", 1.0)
    s.append("S", "2026-01-05T05:30:00+05:30", "2026-01-05T12:00:00+06:00", 2.0)      # same valid instant, same known instant
    assert s.count() == 2 and len(s.history("S", "2026-01-05T00:00:00Z")) == 2
    assert s.as_of("2026-01-05T11:59:59+05:30")[0].value == 1.0 or s.as_of("2026-01-05T11:59:59+05:30")[0].value == 2.0


# ---------------------------------------------------------------------------------------------------------------- earlier records byte-identical
def test_earlier_files_are_byte_and_inode_identical_after_later_appends(tmp_path):
    s = RevisionStore(tmp_path / "w", PROV, DS)
    for i in range(5):
        s.append("S", iso(0), iso(i), float(i))
    s.append("S", iso(24), iso(30), 9.0)
    before = snapshot(s.root)
    for i in range(5, 12):
        s.append("S", iso(0), iso(i), float(i))
        s.append("T", iso(48), iso(60 + i), float(i))
    after = snapshot(s.root)
    assert all(after[k] == v for k, v in before.items()), "an earlier file changed"
    assert len(after) > len(before)
    assert all(not os.access(s.root / k, os.W_OK) or (s.root / k).stat().st_mode & 0o222 == 0 for k in before if k.startswith("objects"))


# ---------------------------------------------------------------------------------------------------------------- concurrency
def test_threads_many_appenders_one_chain_and_many_chains(tmp_path):
    s = RevisionStore(tmp_path / "th", PROV, DS)
    errs = []

    def work(i):
        try:
            st2 = RevisionStore(tmp_path / "th", PROV, DS)             # separate instance, same root
            for j in range(10):
                st2.append("shared", iso(0), iso(100), float(i * 100 + j))
                st2.append(f"own{i}", iso(0), iso(j), float(j))
        except Exception as e:                                          # noqa: BLE001
            errs.append(repr(e))
    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs, errs[:3]
    assert s.count() == 8 * 10 + 8 * 10
    h = s.history("shared", iso(0))
    assert [r.seq for r in h] == list(range(80)) and len({r.value for r in h}) == 80
    assert s.audit()["ok"]


_CHILD = textwrap.dedent("""
    import sys
    from src.dataplatform.revisions import RevisionStore
    root, who, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    s = RevisionStore(root, "simulated", "fundamentals")
    for j in range(n):
        s.append("shared", "2026-01-05T00:00:00.000Z", "2026-01-06T00:00:00.000Z", float(who * 1000 + j))
        s.append("own%d" % who, "2026-01-05T00:00:00.000Z", "2026-01-06T00:00:00.000Z", float(j))
""")


def test_processes_append_to_one_chain_without_loss_or_duplication(tmp_path):
    root = tmp_path / "pr"
    RevisionStore(root, PROV, DS)
    procs = [subprocess.Popen([sys.executable, "-c", _CHILD, str(root), str(i), "12"], cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}) for i in range(4)]
    assert all(p.wait(timeout=180) == 0 for p in procs)
    s = RevisionStore(root, PROV, DS)
    h = s.history("shared", "2026-01-05T00:00:00.000Z")
    assert [r.seq for r in h] == list(range(48)) and len({r.value for r in h}) == 48 and s.count() == 96
    assert s.audit()["ok"]


_KILLME = textwrap.dedent("""
    import sys
    from src.dataplatform.revisions import RevisionStore
    s = RevisionStore(sys.argv[1], "simulated", "fundamentals")
    j = 0
    while True:
        s.append("k", "2026-01-05T00:00:00.000Z", "2026-01-06T00:00:00.000Z", float(j))
        j += 1
        print(j, flush=True)
""")


def test_kill_9_mid_append_is_detected_or_clean_never_silently_accepted(tmp_path):
    outcomes = set()
    for trial in range(8):
        root = tmp_path / f"kill{trial}"
        p = subprocess.Popen([sys.executable, "-c", _KILLME, str(root)], cwd=ROOT, stdout=subprocess.PIPE, env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
        p.stdout.readline()
        time.sleep(0.05 + 0.04 * trial)
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        s = RevisionStore(root, PROV, DS)
        committed = sorted(f for f in (root / "fetches").glob("*.json"))
        try:
            chains = s.chains()                                          # a partial write must not break readers or leak into them
            n = sum(len(v) for v in chains.values())
        except RevisionCorruption:
            n = None
        rep = s.audit()
        bad = {p["kind"] for p in rep["problems"]}
        assert bad <= {"temporary_file", "revision_record_missing", "orphan_object"}, bad          # nothing else: no corrupt, no broken chain
        if n is not None:
            assert n == len(committed)                                    # exactly the committed records are visible
            assert [r.seq for r in s.history("k", "2026-01-05T00:00:00.000Z")] == list(range(n))
        outcomes.add("clean" if rep["ok"] and not bad - {"orphan_object"} else "detected")
        # the store remains usable: appending after a crash continues the chain
        s.append("k", "2026-01-05T00:00:00.000Z", "2026-01-06T00:00:00.000Z", 123456.0)
    assert outcomes <= {"clean", "detected"}


def test_partial_write_object_without_fetch_record_is_reported_deterministically(tmp_path, monkeypatch):
    from src.dataplatform.rawstore import RawStore
    s = RevisionStore(tmp_path / "pw", PROV, DS)
    s.append("S", iso(0), iso(1), 1.0)
    real = RawStore._create
    calls = {"n": 0}

    def crash_on_fetch(path, data):
        calls["n"] += 1
        if "fetches" in str(path):
            raise KeyboardInterrupt("simulated crash between the object and its fetch record")
        return real(path, data)
    monkeypatch.setattr(RawStore, "_create", staticmethod(crash_on_fetch))
    with pytest.raises(KeyboardInterrupt):
        s.append("S", iso(0), iso(2), 2.0)
    monkeypatch.undo()
    assert s.count() == 1 and [r.value for r in s.history("S", iso(0))] == [1.0]
    assert "revision_record_missing" in kinds(s) and not s.audit()["ok"]
    s.append("S", iso(0), iso(2), 2.0)                                     # same retry completes the commit
    assert s.audit()["ok"] and s.count() == 2


# ---------------------------------------------------------------------------------------------------------------- tamper, truncation, deletion
def _populated(tmp_path, name="tm"):
    s = RevisionStore(tmp_path / name, PROV, DS)
    for i in range(4):
        s.append("S", iso(0), iso(i), float(i))
    s.append("S", iso(24), iso(30), 5.0)
    return s


def _fetch_files(s):
    return sorted((s.root / "fetches").glob("*.json"))


def _force_write(p: Path, data: bytes):
    p.chmod(0o644)
    p.write_bytes(data)


def test_clean_store_audits_ok_and_head_matches(tmp_path):
    s = _populated(tmp_path)
    rep = s.audit(expected_head=s.head_digest())
    assert rep["ok"] and rep["records"] == 5 and rep["head_digest"] == s.head_digest()


def test_body_tamper_detected(tmp_path):
    s = _populated(tmp_path)
    r = s.history("S", iso(0))[1]
    obj = s.root / "objects" / r.body_sha256[:2] / r.body_sha256
    _force_write(obj, obj.read_bytes().replace(b'"value":1.0', b'"value":9.0'))
    assert not s.audit()["ok"]
    with pytest.raises(Exception):
        s.chains()


def test_fetch_record_time_edit_detected(tmp_path):
    s = _populated(tmp_path)
    f = _fetch_files(s)[0]
    d = json.loads(f.read_text())
    if "temporal" in d:
        d["temporal"]["known_time"] = "2020-01-01T00:00:00.000Z"
    _force_write(f, json.dumps(d, sort_keys=True, indent=1).encode())
    assert not s.audit()["ok"]


def test_deleting_a_middle_record_is_detected(tmp_path):
    s = _populated(tmp_path)
    mid = s.history("S", iso(0))[1]
    f = next(x for x in _fetch_files(s) if json.loads(x.read_text())["sha256"] == mid.body_sha256)
    f.chmod(0o644)
    f.unlink()
    rep = s.audit()
    assert not rep["ok"] and kinds(s) & {"revision_chain_broken", "revision_record_missing"}


def test_deleting_the_object_of_a_record_is_detected(tmp_path):
    s = _populated(tmp_path)
    r = s.history("S", iso(0))[0]
    o = s.root / "objects" / r.body_sha256[:2] / r.body_sha256
    o.chmod(0o644)
    o.unlink()
    assert not s.audit()["ok"]


def test_truncation_of_newest_record_and_its_fetch_is_only_detectable_against_the_head(tmp_path):
    s = _populated(tmp_path)
    head = s.head_digest()
    last = s.history("S", iso(24))[0]
    f = next(x for x in _fetch_files(s) if json.loads(x.read_text())["sha256"] == last.body_sha256)
    o = s.root / "objects" / last.body_sha256[:2] / last.body_sha256
    for p in (f, o):
        p.chmod(0o644)
        p.unlink()
    assert s.audit()["ok"]                                                     # self-consistent: documented limitation
    rep = s.audit(expected_head=head)
    assert not rep["ok"] and "head_mismatch" in {p["kind"] for p in rep["problems"]}
    # truncating the tail of a chain with seq>0
    s2 = _populated(tmp_path, "tm2")
    head2 = s2.head_digest()
    tail = s2.history("S", iso(0))[-1]
    for p in (next(x for x in _fetch_files(s2) if json.loads(x.read_text())["sha256"] == tail.body_sha256), s2.root / "objects" / tail.body_sha256[:2] / tail.body_sha256):
        p.chmod(0o644)
        p.unlink()
    assert s2.audit()["ok"] and not s2.audit(expected_head=head2)["ok"]


def test_insertion_of_a_forged_record_into_a_chain_is_detected(tmp_path):
    s = _populated(tmp_path)
    r = s.history("S", iso(0))[1]
    body = json.loads((s.root / "objects" / r.body_sha256[:2] / r.body_sha256).read_text())
    body["value"] = 999.0
    forged = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    h = hashlib.sha256(forged).hexdigest()
    p = s.root / "objects" / h[:2] / h
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(forged)
    assert "revision_record_missing" in kinds(s)                                # an uncommitted forged body is reported


# ---------------------------------------------------------------------------------------------------------------- MarketStore adapter
@pytest.fixture
def clock(monkeypatch):
    from src.marketdata import storage
    state = {"t": "2026-01-10T10:00:00Z"}
    monkeypatch.setattr(storage, "now", lambda: state["t"])
    return state


def _bars(idx, close):
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 10.0}, index=pd.DatetimeIndex(idx))


def test_marketstore_overwrite_captured_without_touching_marketstore(tmp_path, clock):
    ms = MarketStore(tmp_path)
    key = ms.key("massive", "stocks", "AAA")
    rs = RevisionStore(tmp_path / "rev", PROV, DS)
    idx = pd.to_datetime(["2026-01-05", "2026-01-06"])
    res = R.capture_market_bars(rs, ms, key, _bars(idx, [10.0, 11.0]))
    assert res["upsert"]["added"] == 2
    clock["t"] = "2026-01-12T09:00:00Z"
    res2 = R.capture_market_bars(rs, ms, key, _bars(idx, [10.0, 12.5]))
    assert res2["upsert"]["revised"] == 1 and res2["revisions_recorded"] == 1
    series = R.bar_series_key(key)
    old_view = {r.valid_time: r.value["close"] for r in rs.as_of("2026-01-11T00:00:00Z", series)}
    new_view = {r.valid_time: r.value["close"] for r in rs.as_of("2026-01-13T00:00:00Z", series)}
    assert old_view["2026-01-06T00:00:00.000Z"] == 11.0 and new_view["2026-01-06T00:00:00.000Z"] == 12.5
    assert old_view["2026-01-05T00:00:00.000Z"] == new_view["2026-01-05T00:00:00.000Z"] == 10.0
    assert rs.count() == 3 and rs.audit()["ok"]
    # MarketStore still overwrites (documented): its own view has only the new value
    assert float(ms.read_bars(key).loc["2026-01-06", "close"]) == 12.5
    # sync is idempotent and read-only
    before = Path(ms.path).read_bytes()
    r3 = R.sync_market_bars(rs, ms, key)
    assert r3["appended"] == 0 and rs.count() == 3 and Path(ms.path).read_bytes() == before


def test_sync_uses_a_read_only_connection(tmp_path, clock):
    ms = MarketStore(tmp_path)
    key = ms.key("massive", "stocks", "AAA")
    ms.upsert_bars(key, _bars(pd.to_datetime(["2026-01-05"]), [1.0]))
    rs = RevisionStore(tmp_path / "rev", PROV, DS)
    src = Path(R.__file__).read_text()
    assert "mode=ro" in src
    R.sync_market_bars(rs, ms, key)
    assert rs.count() == 1


# RETIRED (round 16, independent verifier): src/marketdata/store.py was legitimately edited in round 15 (an assert on sort order and a NaT check became ValueErrors); replacement tests with the same intent and the new behaviour are in tests/test_verify_phase2_section5r16_replacements.py. The assertions below are untouched.
@pytest.mark.skip(reason="RETIRED: store.py edited in round 15 to replace an assert; the diff is pinned by the replacement")
def test_marketstore_source_is_unchanged_since_the_base_commit():
    out = subprocess.run(["git", "diff", "--stat", "16d55c5", "HEAD", "--", "src/marketdata/storage.py", "src/marketdata/store.py"], cwd=ROOT, capture_output=True, text=True).stdout
    assert out.strip() == ""


# ---------------------------------------------------------------------------------------------------------------- Parquet export
def test_parquet_checksum_schema_evolution_and_licence_gate(tmp_path):
    s = RevisionStore(tmp_path / "pq", PROV, DS)
    s.append("S", iso(0), iso(1), {"close": 1.0, "volume": 5})
    out1 = tmp_path / "e1.parquet"
    m1 = s.export_parquet(out1)
    s.append("S", iso(0), iso(2), {"close": 2.0, "volume": 6, "vwap": 1.5})              # a new key appears: additive column
    out2 = tmp_path / "e2.parquet"
    m2 = s.export_parquet(out2)
    d1, d2 = R.read_parquet(out1), R.read_parquet(out2)
    assert len(d1) == 1 and len(d2) == 2 and "v.vwap" not in d1 and "v.vwap" in d2
    assert pd.isna(d2["v.vwap"].iloc[0]) and d2["v.vwap"].iloc[1] == 1.5
    assert m1["head_digest"] != m2["head_digest"] and m2["rows"] == 2
    assert hashlib.sha256(out2.read_bytes()).hexdigest() == m2["file_sha256"]
    raw = bytearray(out2.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    out2.write_bytes(bytes(raw))
    with pytest.raises(RevisionCorruption):
        R.read_parquet(out2)
    Path(str(out1) + ".manifest.json").unlink()
    with pytest.raises(RevisionCorruption):
        R.read_parquet(out1)
    q = RevisionStore(tmp_path / "q", QPROV, QDS)
    q.append("S", iso(0), iso(1), 1.0)
    with pytest.raises(registry.LicenceError):
        q.export_parquet(tmp_path / "q.parquet")
    assert not (tmp_path / "q.parquet").exists()
    # unknown-licence row is denied too
    for r in registry.ROWS:
        if not r.licence.permits("redistribution"):
            u = RevisionStore(tmp_path / f"u_{r.provider}_{r.dataset}", r.provider, r.dataset)
            with pytest.raises(registry.LicenceError):
                u.export_parquet(tmp_path / "u.parquet")
            break


# ---------------------------------------------------------------------------------------------------------------- more attacks
@pytest.mark.parametrize("name", ["token=abc123", "api_key=SECRET", "Bearer abcdefghijklmnop", "a/b", "../x", "a b", "é日本", "line\nbreak", "x" * 300, "a|b\n1", "sk-abcdefghijklmnopqrstuvwxyz0123456789", "?x=1&password=pw", "key", "secret"])
def test_unusual_series_names_never_brick_the_store_and_round_trip_exactly(tmp_path, name):
    s = RevisionStore(tmp_path / "odd", PROV, DS)
    s.append(name, iso(0), iso(1), 1.0)
    s.append(name, iso(0), iso(2), 2.0)
    assert s.series() == [name] and [r.value for r in s.history(name, iso(0))] == [1.0, 2.0]
    assert s.audit(expected_head=s.head_digest())["ok"] and s.count() == 2


def test_deleting_the_first_record_and_swapping_two_fetch_records_are_detected(tmp_path):
    s = _populated(tmp_path, "first")
    first = s.history("S", iso(0))[0]
    f = next(x for x in _fetch_files(s) if json.loads(x.read_text())["sha256"] == first.body_sha256)
    f.chmod(0o644)
    f.unlink()
    assert not s.audit()["ok"]
    s2 = _populated(tmp_path, "swap")
    h = s2.history("S", iso(0))
    fa = next(x for x in _fetch_files(s2) if json.loads(x.read_text())["sha256"] == h[1].body_sha256)
    fb = next(x for x in _fetch_files(s2) if json.loads(x.read_text())["sha256"] == h[2].body_sha256)
    a, b = fa.read_bytes(), fb.read_bytes()
    _force_write(fa, b)
    _force_write(fb, a)
    assert not s2.audit()["ok"]


def test_a_complete_consistent_rewrite_of_the_whole_dataset_is_only_caught_by_an_external_head(tmp_path):
    """Documented limit (tamper-evident, not tamper-proof): rebuild the dataset with other values through the public API on a fresh root; it audits clean, and only the head digest kept elsewhere differs."""
    s = _populated(tmp_path, "orig")
    head = s.head_digest()
    forged = RevisionStore(tmp_path / "forged", PROV, DS)
    for i in range(4):
        forged.append("S", iso(0), iso(i), float(i) + (100 if i == 2 else 0))
    forged.append("S", iso(24), iso(30), 5.0)
    assert forged.audit()["ok"] and not forged.audit(expected_head=head)["ok"]


def test_the_raw_store_audit_stays_red_after_a_crash_until_a_human_acts(tmp_path, monkeypatch):
    """Observation recorded as a test: a left-over .tmp- file (kill -9 inside the write-once primitive) is an audit ERROR with no repair tool in the API; the store keeps working."""
    s = RevisionStore(tmp_path / "tmpf", PROV, DS)
    s.append("S", iso(0), iso(1), 1.0)
    (s.root / "objects" / "ab").mkdir(parents=True, exist_ok=True)
    (s.root / "objects" / "ab" / ".tmp-deadbeef").write_bytes(b"partial")
    assert "temporary_file" in kinds(s) and not s.audit()["ok"]
    s.append("S", iso(0), iso(2), 2.0)
    assert s.count() == 2 and "temporary_file" in kinds(s)
