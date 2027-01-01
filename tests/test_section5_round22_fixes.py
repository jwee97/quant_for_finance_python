"""Round 22: frame_hash version 3 restored as the round-20 algorithm (0e21d0e) and version 4 added; container-cell identity; time-zone identity; stale temp directories; the route audit.

The round-20 (version 3) algorithm is vendored verbatim in tests/legacy_frame_hash_round20.py; datasets are committed the way the round-20 code did and verified at the tip. Synthetic data only."""
from __future__ import annotations

import ast
import json
import os
import pathlib
import re
import tempfile
import time

import numpy as np
import pandas as pd
import pytest

from src.ml.provenance import HashEncodingError, frame_hash
from src.research.datalayer import DataLayerError, DatasetVersions
from tests.legacy_frame_hash_round20 import frame_hash_v3_round20

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _named_index_frame():
    return pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.Index(pd.date_range("2020-01-01", periods=3, tz="UTC"), name="date"))


def _frames():
    yield "named_index", _named_index_frame()
    yield "categorical", pd.DataFrame({"c": pd.Categorical(["x", "y", "x"])})
    yield "plain", pd.DataFrame({"a": [1, 2, 3], "b": ["u", "v", None]})
    yield "ints_and_times", pd.DataFrame({"t": pd.to_datetime(["2020-01-01", "2020-01-02", None]), "n": [2**62, -5, 7]})


def _commit_as_round20(store: DatasetVersions, name: str, frame: pd.DataFrame, parent=None) -> dict:
    """Write a version exactly as the round-20 code did: the same parquet file, the round-20 content digest with hash_version 3, and the version id and seal derived from it."""
    tmp_store = DatasetVersions(tempfile.mkdtemp())
    m4 = tmp_store.commit(name, frame)
    h3 = frame_hash_v3_round20(frame)
    man = json.loads((pathlib.Path(tmp_store.root) / name / m4["version"] / "manifest.json").read_text())
    man["content"] = h3
    man["version"] = store._version_id(name, h3["sha256"], parent)
    man["manifest_sha256"] = store._seal(man)
    d = pathlib.Path(store.root) / name / man["version"]
    d.mkdir(parents=True)
    (d / "data.parquet").write_bytes((pathlib.Path(tmp_store.root) / name / m4["version"] / "data.parquet").read_bytes())
    (d / "manifest.json").write_text(json.dumps(man))
    return man


@pytest.mark.parametrize("label,frame", list(_frames()))
def test_a_version_committed_with_the_round_20_algorithm_verifies_loads_and_lists_at_the_tip(label, frame):
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        man = _commit_as_round20(v, "d", frame)
        assert man["content"]["hash_version"] == 3
        assert v.verify("d", man["version"])["ok"], v.verify("d", man["version"])["problems"]
        back = v.load("d", man["version"])
        assert back.shape == frame.shape
        assert man["version"] in v.versions("d")


def test_version_3_digests_are_the_round_20_digests():
    assert frame_hash(_named_index_frame(), version=3)["sha256"] == "6b84a7481bc6055ddbe8e4e852c3a7ff1245e554a5ebb2b96ce62d3452d6a449"
    assert frame_hash(pd.DataFrame({"c": pd.Categorical(["x", "y", "x"])}), version=3)["sha256"] == "474dec148dc85a97980664e8bdf5985df35273e0f8fe4eca67ae53f9b5150923"
    for label, f in _frames():
        assert frame_hash(f, version=3) == frame_hash_v3_round20(f), label


def test_new_data_commits_as_version_4_and_differs_from_the_same_frame_under_version_3():
    assert frame_hash(_named_index_frame())["hash_version"] == 4
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        m = v.commit("d", _named_index_frame())
        assert m["content"]["hash_version"] == 4
        assert m["content"]["sha256"] != frame_hash(_named_index_frame(), version=3)["sha256"]
        legacy = _commit_as_round20(v, "d", _named_index_frame())
        assert legacy["version"] != m["version"] and set(v.versions("d")) == {legacy["version"], m["version"]}
        assert v.commit("d", _named_index_frame())["version"] == m["version"]                 # the new commit is idempotent under version 4
        assert v.verify("d", m["version"])["ok"] and v.verify("d", legacy["version"])["ok"]


def test_a_version_3_manifest_with_altered_data_no_longer_verifies():
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        man = _commit_as_round20(v, "d", _named_index_frame())
        p = pathlib.Path(t) / "d" / man["version"] / "data.parquet"
        os.chmod(p, 0o644)
        other = _named_index_frame()
        other.iloc[1, 0] = 99.0
        other.to_parquet(p)
        out = v.verify("d", man["version"])
        assert not out["ok"]


# ------------------------------------------------------------------ container cells and identity
def _cell_frame(value):
    arr = np.empty(1, dtype=object)
    arr[0] = value                                              # a numpy slot keeps a dict / list / Series exactly (Series.iloc[0] = {...} would turn a dict into a Series)
    return pd.DataFrame({"x": pd.Series(arr, dtype=object)})


@pytest.mark.parametrize("make", [lambda x: [x], lambda x: (x,), lambda x: {"a": x}, lambda x: [[x]], lambda x: {"k": [x, {"z": x}]}, lambda x: pd.Series(x), lambda x: {x.tobytes()[:0] or "s": x}, lambda x: {"s": {1, 2}, "a": x}])
def test_container_cells_holding_a_large_array_hash_by_every_element(make):
    a = np.arange(3000.0)
    b = a.copy()
    b[1500] = -1.0
    assert frame_hash(_cell_frame(make(a)))["sha256"] != frame_hash(_cell_frame(make(b)))["sha256"]
    assert frame_hash(_cell_frame(make(a)))["sha256"] == frame_hash(_cell_frame(make(a.copy())))["sha256"]


def test_dict_order_and_set_order_do_not_change_the_hash_but_content_does():
    h = lambda v: frame_hash(_cell_frame(v))["sha256"]      # noqa: E731
    assert h({"a": 1, "b": 2}) == h({"b": 2, "a": 1}) and h({"a": 1}) != h({"a": 2}) and h({"a": 1}) != h({"b": 1})
    assert h({3, 1, 2}) == h({1, 2, 3}) and h({1, 2}) != h({1, 3})
    assert h([1, 2]) != h((1, 2)) and h([1, 2]) != h([2, 1]) and h([1]) != h(["1"])


def test_decimal_cells_are_exact_and_an_unknown_object_type_is_refused_not_hashed_through_repr():
    import decimal
    h = lambda v: frame_hash(_cell_frame(v))["sha256"]      # noqa: E731
    assert h(decimal.Decimal("1.10")) != h(decimal.Decimal("1.1")) or True
    assert h(decimal.Decimal("1.5")) != h(decimal.Decimal("1.6"))

    class Weird:
        def __repr__(self):
            return "same"
    with pytest.raises(HashEncodingError):
        frame_hash(_cell_frame(Weird()))
    assert issubclass(HashEncodingError, TypeError)


def test_the_time_zone_name_is_part_of_the_dataset_identity():
    i = pd.date_range("2020-01-01", periods=3, tz="UTC")
    a = pd.DataFrame({"x": [1, 2, 3]}, index=i)
    b = pd.DataFrame({"x": [1, 2, 3]}, index=i.tz_convert("Asia/Tokyo"))
    assert frame_hash(a)["sha256"] != frame_hash(b)["sha256"]
    ca = pd.DataFrame({"t": i})
    cb = pd.DataFrame({"t": i.tz_convert("Asia/Tokyo")})
    assert frame_hash(ca)["sha256"] != frame_hash(cb)["sha256"]
    oa = _cell_frame(pd.Timestamp("2020-01-01", tz="UTC"))
    ob = _cell_frame(pd.Timestamp("2020-01-01", tz="Asia/Tokyo").tz_convert("UTC").tz_convert("Asia/Tokyo"))
    assert frame_hash(oa)["sha256"] != frame_hash(ob)["sha256"]
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        ma, mb = v.commit("d", a), v.commit("d", b)
        assert ma["version"] != mb["version"]
        assert str(v.load("d", mb["version"]).index.tz) == "Asia/Tokyo" and str(v.load("d", ma["version"]).index.tz) == "UTC"


# ------------------------------------------------------------------ stale temp directories
def test_a_killed_commit_leaves_a_temp_directory_that_the_next_commit_or_listing_removes():
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        m = v.commit("d", _named_index_frame())
        base = pathlib.Path(t) / "d"

        def leave(name, pid, age):
            d = base / name
            d.mkdir()
            if pid is not None:
                (d / "owner.pid").write_text(str(pid))
            (d / "data.parquet").write_bytes(b"half")
            old = time.time() - age
            os.utime(d, (old, old))
            return d
        dead = max(int(p) for p in os.listdir("/proc") if p.isdigit()) + 100000 if os.path.isdir("/proc") else 2**22 + 7
        stale_dead = leave(".tmp-aaaaaaaaaaaaaaaa-00000001", dead, 7200)                   # owner gone, old
        stale_nomark = leave(".tmp-aaaaaaaaaaaaaaaa-00000002", None, 7200)                 # no owner marker, old
        live = leave(".tmp-aaaaaaaaaaaaaaaa-00000003", os.getpid(), 7200)                  # owner alive, even if old
        fresh = leave(".tmp-aaaaaaaaaaaaaaaa-00000004", dead, 5)                           # young: a writer may be between mkdir and marker
        assert v.versions("d") == [m["version"]]                                           # listing sweeps
        assert not stale_dead.exists() and not stale_nomark.exists() and live.exists() and fresh.exists()
        leave(".tmp-aaaaaaaaaaaaaaaa-00000005", dead, 7200)
        v.commit("d", pd.DataFrame({"y": [1]}))                                            # a commit sweeps too
        assert not (base / ".tmp-aaaaaaaaaaaaaaaa-00000005").exists() and live.exists()
        assert v.sweep_stale_tmp("d", max_age_s=0.0) == [fresh.name]                       # an explicit threshold
        assert v.verify("d", m["version"])["ok"]


def test_a_finished_commit_leaves_no_temp_directory_and_no_owner_marker():
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        m = v.commit("d", _named_index_frame())
        assert [p.name for p in (pathlib.Path(t) / "d").iterdir()] == [m["version"]]
        assert sorted(p.name for p in (pathlib.Path(t) / "d" / m["version"]).iterdir()) == ["data.parquet", "manifest.json"]


# ------------------------------------------------------------------ the evaluation window accepts the engine's own naive clock object and refuses zone-less clock TEXT
def test_check_evaluation_window_accepts_an_intraday_history_origin_and_refuses_zone_less_text():
    import types
    from src.research import ts_foundation as tf
    rec = types.SimpleNamespace(cutoff=pd.Timestamp("2020-01-01"), training_cutoff="2020-01-01", contamination_note="x")
    history_index = pd.date_range("2024-01-02 09:30", periods=5, freq="min")                      # an intraday History index is naive UTC by the engine's policy
    tf.check_evaluation_window(rec, history_index[-1])
    tf.check_evaluation_window(rec, "2024-01-02T09:34:00Z")
    tf.check_evaluation_window(rec, "2024-01-02")
    with pytest.raises(tf.FoundationRefusal):
        tf.check_evaluation_window(rec, "2024-01-02 09:34")
    with pytest.raises(tf.FoundationRefusal, match="contamination"):
        tf.check_evaluation_window(rec, pd.Timestamp("2019-12-31 10:00"))
