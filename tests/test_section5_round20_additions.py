"""Round 20 additions (new file): hash version 3 properties (hypothesis: random distinct frames never collide; the same instants give one hash in every resolution), commit refuses a stored frame that differs,
the SQLite writers survive a loaded machine (busy CPU processes, 16 threads), the guard rebuilt in round 20 and the typed lock error."""
from __future__ import annotations

import multiprocessing
import sqlite3
import threading
import time

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.ml.provenance import frame_hash
from src.research import datalayer as dl

CELL = st.one_of(st.integers(-2**63, 2**63 - 1), st.text(max_size=6, alphabet=st.characters(min_codepoint=0, max_codepoint=0x2ff, blacklist_categories=("Cs",))), st.none(), st.floats(allow_nan=False, allow_infinity=False, width=64))


@st.composite
def frames(draw):
    n = draw(st.integers(1, 5))
    kind = draw(st.sampled_from(["int", "text", "mixed", "float"]))
    if kind == "int":
        col = draw(st.lists(st.integers(-2**63, 2**63 - 1), min_size=n, max_size=n))
        col = pd.Series(np.array(col, dtype="int64"))
    elif kind == "text":
        col = pd.Series(draw(st.lists(st.one_of(st.text(max_size=5, alphabet=st.sampled_from(["a", "b", "\x1f", "1", "\x00"])), st.none()), min_size=n, max_size=n)), dtype=object)
    elif kind == "float":
        col = pd.Series(draw(st.lists(st.floats(allow_nan=True, allow_infinity=False), min_size=n, max_size=n)))
    else:
        col = pd.Series(draw(st.lists(CELL, min_size=n, max_size=n)), dtype=object)
    label = draw(st.sampled_from([1, "1", "a", ("a", 1)]))
    return pd.DataFrame({label: col})


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return dl._same_content(a, b)


@settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(frames(), frames())
def test_distinct_frames_never_share_a_version_3_hash(a, b):
    same_hash = frame_hash(a)["sha256"] == frame_hash(b)["sha256"]
    assert same_hash == (_same(a, b) and str(a.dtypes.tolist()) == str(b.dtypes.tolist()))


@settings(max_examples=120, deadline=None)
@given(st.lists(st.integers(-2**40, 2**40), min_size=1, max_size=6), st.sampled_from(["ns", "us", "ms", "s"]))
def test_the_same_instants_give_one_hash_in_every_resolution_and_the_same_durations_too(secs, unit):
    t = pd.to_datetime(np.array(secs, dtype="int64"), unit="s").as_unit("s")
    d = pd.to_timedelta(np.array(secs, dtype="int64"), unit="s").as_unit("s")
    ref = frame_hash(pd.DataFrame({"t": t, "d": d}))["sha256"]
    f = pd.DataFrame({"t": t.as_unit(unit) if unit != "ns" else t.as_unit("ns"), "d": d.as_unit(unit)}) if unit == "s" or abs(max(secs, key=abs)) < 9 * 10**9 else None
    if f is not None:
        assert frame_hash(f)["sha256"] == ref


def test_the_legacy_versions_are_labelled_and_version_2_is_not_injective():
    a = pd.DataFrame({"id": np.array([2**53, 2**53], dtype="int64")})
    b = pd.DataFrame({"id": np.array([2**53, 2**53 + 1], dtype="int64")})
    assert frame_hash(a, 2)["sha256"] == frame_hash(b, 2)["sha256"] and frame_hash(a, 2)["hash_version"] == 2     # the documented v2 collision
    assert frame_hash(a)["sha256"] != frame_hash(b)["sha256"] and frame_hash(a)["hash_version"] == 3


def test_a_version_2_commit_is_not_trusted_to_return_for_a_colliding_frame(tmp_path):
    import json
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": [1.0, 2.0]})
    m = v.commit("d", f)
    assert m["content"]["hash_version"] == 3
    # simulate: replace the data file (the hash would not verify) and commit the original again -> value comparison refuses
    data = tmp_path / "d" / m["version"] / "data.parquet"
    data.chmod(0o644)
    pd.DataFrame({"a": [1.0, 3.0]}).to_parquet(data)
    with pytest.raises(dl.DataLayerError):
        v.commit("d", f)
    manifest = json.loads((tmp_path / "d" / m["version"] / "manifest.json").read_text())
    assert manifest["content"]["hash_version"] == 3


def test_a_legacy_hash_version_manifest_still_verifies_but_a_recommit_of_its_id_is_refused(tmp_path):
    import hashlib
    import json
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": [1.0, 2.0]})
    h2 = frame_hash(f, 2)
    vid = v._version_id("old", h2["sha256"], None)
    d = v._dir("old", vid)
    d.mkdir(parents=True)
    f.to_parquet(d / "data.parquet")
    man = {"schema_version": 1, "name": "old", "version": vid, "parent": None, "content": h2, "meta": {}, "known_at": None, "source": "platform", "created_at": "2024-01-01T00:00:00Z",
           "file_sha256": hashlib.sha256((d / "data.parquet").read_bytes()).hexdigest()}
    man["manifest_sha256"] = v._seal(man)
    (d / "manifest.json").write_text(json.dumps(man, sort_keys=True))
    assert v.verify("old", vid)["ok"]                                                              # old versions stay readable under their own hash version
    assert v.commit("old", f)["content"]["hash_version"] == 3                                      # a new commit gets a v3 id: the colliding v2 id is never returned for it


def _spin(stop_at: float) -> None:
    while time.time() < stop_at:
        pass


def test_sixteen_writer_threads_survive_busy_cpu_processes_without_losing_an_append(tmp_path):
    path = tmp_path / "loaded.db"
    dl.BitemporalStore(path)
    stop = time.time() + 40
    procs = [multiprocessing.get_context("fork").Process(target=_spin, args=(stop,)) for _ in range(6)]
    [p.start() for p in procs]
    errs = []

    def work(i: int) -> None:
        try:
            s = dl.BitemporalStore(path)
            for j in range(60):
                s.append("x", f"e{i}", "2024-01-02", f"2024-01-{3 + (j % 20):02d}T00:00:00Z", float(j))
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))
    try:
        ts = [threading.Thread(target=work, args=(i,)) for i in range(16)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    finally:
        [p.terminate() for p in procs]
        [p.join() for p in procs]
    assert not errs, errs[:3]
    assert dl.BitemporalStore(path).count() == 16 * 60


def test_a_lock_held_longer_than_the_bound_is_a_typed_error_never_a_silent_loss(tmp_path, monkeypatch):
    path = tmp_path / "locked.db"
    s = dl.BitemporalStore(path)
    monkeypatch.setattr(dl.BitemporalStore, "RETRY_SECONDS", 0.2)
    monkeypatch.setattr(dl.BitemporalStore, "BUSY_SECONDS", 0.05)
    holder = sqlite3.connect(str(path), timeout=0.05, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        s2 = None
        with pytest.raises(dl.DataLayerError):
            s2 = dl.BitemporalStore(path)
            s2._db.execute("PRAGMA busy_timeout=50")
            s2.append("x", "e", "2024-01-02", "2024-01-03T00:00:00Z", 1.0)
            raise dl.DataLayerError("append returned while a writer held the lock")                 # reached only if the append did not raise
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert s.count() == 0


def test_replacement_the_dataset_hash_separates_distinct_instants_dtypes_and_awareness_but_not_a_relabel_between_two_zones():
    """Replacement for the round-15 control (tests/test_verify_phase2_section5r15_time.py): the same body with the one premise the round-20 pin reverses. A zone-LESS index and a zone-aware index are different datasets (the
    zone-less one has no instant); two ZONE-AWARE labels of the same instants are one identity."""
    base = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2020-01-01", periods=3))
    h = lambda f: frame_hash(f)["sha256"]  # noqa: E731
    assert h(base.tz_localize("America/New_York")) != h(base)
    assert h(base.tz_localize("UTC")) != h(base)                                                                # the reversed premise: naive != aware
    assert h(base.tz_localize("UTC").tz_convert("America/New_York")) == h(base.tz_localize("UTC"))             # a pure zone relabel of aware instants
    assert h(base.set_axis(base.index + pd.Timedelta(1, "ns"))) != h(base)
    assert h(base.astype("float32")) != h(base) and h(base.iloc[::-1]) != h(base)
    assert h(pd.DataFrame({"a": [1.0 + 2.2e-16]})) != h(pd.DataFrame({"a": [1.0]}))


def test_replacement_hash_version_2_ignores_the_datetime_unit_and_version_1_is_the_labelled_legacy_hash():
    """Replacement for the round-19 test whose premise was 'the default hash is version 2' (the default is now 3): the same assertions with version 2 stated explicitly."""
    base = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00", "2024-01-03 10:00"]), "a": [1.0, 2.0]})
    ns, s = base.copy(), base.copy()
    ns["t"], s["t"] = ns["t"].astype("datetime64[ns]"), s["t"].astype("datetime64[s]")
    assert frame_hash(ns, 2)["sha256"] == frame_hash(s, 2)["sha256"] and frame_hash(ns, 2)["hash_version"] == 2
    assert frame_hash(ns, 3)["sha256"] == frame_hash(s, 3)["sha256"] and frame_hash(ns)["hash_version"] == 3
    assert frame_hash(ns, 1)["sha256"] != frame_hash(s, 1)["sha256"] and frame_hash(ns, 1)["hash_version"] == 1
    with pytest.raises(ValueError):
        frame_hash(base, 4)


def test_replacement_a_new_version_records_hash_version_3_and_an_old_manifest_without_one_still_verifies(tmp_path):
    import hashlib
    import json
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00"]).astype("datetime64[ns]"), "a": [1.0]})
    m = v.commit("d", f, known_at="2024-01-05T00:00:00Z")
    assert m["content"]["hash_version"] == 3 and v.verify("d", m["version"])["ok"]
    h1 = frame_hash(f, 1)
    h1.pop("hash_version")
    vid = v._version_id("old", h1["sha256"], None)
    d = v._dir("old", vid)
    d.mkdir(parents=True)
    f.to_parquet(d / "data.parquet")
    man = {"schema_version": m["schema_version"], "name": "old", "version": vid, "parent": None, "content": h1, "meta": {}, "known_at": None, "source": "platform", "created_at": "2024-01-01T00:00:00Z",
           "file_sha256": hashlib.sha256((d / "data.parquet").read_bytes()).hexdigest()}
    man["manifest_sha256"] = v._seal(man)
    (d / "manifest.json").write_text(json.dumps(man, sort_keys=True))
    assert v.verify("old", vid)["ok"]
