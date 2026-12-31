"""Round-21 tests (NEW file): PitUniverse final mode strict clock text, fund-lab / API readers convert an aware instant to UTC and refuse a zone-less clock text, frame-hash and commit identity (large arrays, categoricals, index names,
duplicate labels, atomic failed commit, round trip), BitemporalStore thread policy."""
from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd
import pytest

from src.ml.provenance import frame_hash


def test_the_universe_final_mode_refuses_zone_less_clock_text_and_the_legacy_utc_policy_is_explicit():
    from src.research.datalayer import BitemporalStore
    from src.research.universe_pit import PitUniverse, UniverseHistoryError
    u = PitUniverse("u")
    u.record("A", "add", "2020-06-01T12:00:00Z")
    for mode in ("final", "decision"):
        with pytest.raises(UniverseHistoryError):
            u.eligible(["2020-06-01 10:00"], ["A"], as_known=mode)
        with pytest.raises(UniverseHistoryError):
            u.coverage_on(["2020-06-01 13:00"], as_known=mode)
    assert not bool(u.eligible(["2020-06-01"], ["A"])[0].iloc[0]["A"])                                   # date-only text is midnight UTC (documented)
    assert not bool(u.eligible(["2020-06-01T10:00:00Z"], ["A"])[0].iloc[0]["A"]) and bool(u.eligible(["2020-06-01T13:00:00Z"], ["A"])[0].iloc[0]["A"])
    legacy = PitUniverse("l", BitemporalStore(":memory:", naive_clock="utc"))
    legacy.record("A", "add", "2020-06-01T12:00:00Z")
    assert bool(legacy.eligible(["2020-06-01 13:00"], ["A"])[0].iloc[0]["A"])                              # explicit legacy policy only


def test_lab_and_api_date_readers_convert_an_aware_instant_to_utc_and_refuse_zone_less_clock_text():
    from src.fundamentals.lab.book import BookError, StatementBook, ts
    from src.webapp.fundlab_api import ApiError, _date
    assert ts("2023-02-10T00:30:00+05:00") == pd.Timestamp("2023-02-09 19:30")
    assert _date({"d": "2023-02-10T00:30:00+05:00"}, "d") == pd.Timestamp("2023-02-09 19:30")
    for bad in ("2023-02-10 10:00", "2023-02-10T10:00"):
        with pytest.raises(BookError):
            ts(bad)
        with pytest.raises(ApiError):
            _date({"d": bad}, "d")
    assert ts("2023-02-10") == pd.Timestamp("2023-02-10") and ts("2023-02-10 10:00", naive_clock="utc") == pd.Timestamp("2023-02-10 10:00")
    b = StatementBook.from_records([{"ticker": "X", "period_end": "2022-12-31", "metric": "revenue", "value": 1.0, "filed": "2023-02-09"}])
    assert len(b.as_of("2023-02-09T19:30:00Z")) == 0 and len(b.as_of("2023-02-10T00:00:00Z")) == 1
    from src.webapp import ml_api
    assert ml_api._date("date", "2023-02-10T00:30:00+05:00") == "2023-02-09"
    with pytest.raises(ml_api.ApiError):
        ml_api._date("date", "2023-02-10 10:00")


def test_frame_identity_covers_large_arrays_categories_index_names_and_duplicate_labels():
    H = lambda f: frame_hash(f)["sha256"]  # noqa: E731
    a = np.arange(3000.0)
    b = a.copy()
    b[1500] = -1.0
    assert H(pd.DataFrame({"x": pd.Series([a], dtype=object)})) != H(pd.DataFrame({"x": pd.Series([b], dtype=object)}))
    assert H(pd.DataFrame({"x": pd.Series([a], dtype=object)})) == H(pd.DataFrame({"x": pd.Series([a.copy()], dtype=object)}))
    assert H(pd.DataFrame({"x": pd.Series([a.reshape(3, 1000)], dtype=object)})) != H(pd.DataFrame({"x": pd.Series([a], dtype=object)}))   # shape is hashed
    assert H(pd.DataFrame({"x": pd.Series([a.astype("float32")], dtype=object)}) ) != H(pd.DataFrame({"x": pd.Series([a], dtype=object)}))  # so is the dtype
    assert H(pd.DataFrame({"a": [1]}, index=pd.Index([5], name="id"))) != H(pd.DataFrame({"a": [1]}, index=[5]))
    d1, d2 = pd.DataFrame([[1, 2]], columns=["a", "a"]), pd.DataFrame([[2, 1]], columns=["a", "a"])
    assert H(d1) != H(d2) and H(d1) == H(d1.copy())                                                       # duplicate labels are hashed positionally


def test_commit_refuses_what_it_cannot_reproduce_before_writing_anything_and_a_failed_commit_leaves_no_trace():
    from src.research.datalayer import DataLayerError, DatasetVersions
    import decimal
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        bad = {"dup": pd.DataFrame([[1, 2]], columns=["a", "a"]), "zero": pd.DataFrame(index=pd.RangeIndex(3)), "tuple": pd.DataFrame({"a": pd.Series([(1, 2), (3,)], dtype=object)}),
               "decimal": pd.DataFrame({"a": pd.Series([decimal.Decimal("1.10"), decimal.Decimal("2")], dtype=object)}), "mixed": pd.DataFrame({"a": pd.Series([1, "a"], dtype=object)})}
        for k, f in bad.items():
            with pytest.raises(DataLayerError):
                v.commit(k, f)
            assert v.versions(k) == []
            assert not any(p.name.startswith(".tmp") for p in (v.root / k).glob("*")) if (v.root / k).exists() else True
        good = pd.DataFrame({"c": pd.Categorical(["a", "b"], categories=["a", "b", "c"], ordered=True), "f": [1.0, np.nan], "s": ["x", None]}, index=pd.Index([1, 2], name="id"))
        m = v.commit("g", good)
        back = v.load("g", m["version"])
        assert back["c"].dtype == good["c"].dtype and list(back.index.names) == ["id"]
        assert v.commit("g", good)["version"] == m["version"]
        other = good.copy()
        other["c"] = pd.Categorical(["a", "b"], categories=["a", "b", "c"], ordered=False)
        m2 = v.commit("g", other)
        assert m2["version"] != m["version"] and v.load("g", m2["version"])["c"].dtype == other["c"].dtype


def test_a_bitemporal_store_used_from_another_thread_is_a_typed_error_or_works(tmp_path):
    import threading
    from src.research.datalayer import BitemporalStore, DataLayerError
    s = BitemporalStore(tmp_path / "b.sqlite")
    s.append("S", "E", "2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z", 1.0)
    out: list = []

    def work():
        try:
            s.append("S", "E", "2020-01-01T00:00:00Z", "2020-01-03T00:00:00Z", 2.0)
            out.append(len(s.all_revisions("S", "E", "2020-02-01T00:00:00Z")))
        except Exception as exc:  # noqa: BLE001
            out.append(exc)
    th = threading.Thread(target=work)
    th.start()
    th.join()
    assert len(out) == 1 and (out[0] == 2 or isinstance(out[0], DataLayerError))  # thread-safe: the second thread's append is visible, out


def test_replacement_marketstore_and_pointintime_source_changed_only_by_the_documented_hunks_since_the_base_commit():
    """Replacement for the round-20 hunk test (pinned +20 -4 for store.py; the round-20 gates on price, curve, funding, fixing, wide and slice made the true set +39 -15, red at the tip). Pinned exactly: storage.py +10 -2
    (read_bars: the naive_clock policy and the intraday text-bound gate) and store.py +39 -15: the sorted-by-availability check as a raised error instead of an assert, the NaT refusal, the ``_gate_text_clock`` helper
    and its first-line call plus a ``naive_clock`` policy on latest, history, wide, price, curve, funding, fixing and slice (internal calls pass ``naive_clock='utc'`` so the text is gated once)."""
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    num = subprocess.run(["git", "diff", "--numstat", "16d55c5", "HEAD", "--", "src/marketdata/storage.py", "src/marketdata/store.py"], cwd=root, capture_output=True, text=True).stdout.split()
    assert num == ["10", "2", "src/marketdata/storage.py", "39", "15", "src/marketdata/store.py"], num
    diff = subprocess.run(["git", "diff", "-U0", "16d55c5", "HEAD", "--", "src/marketdata/store.py"], cwd=root, capture_output=True, text=True).stdout
    added = "\n".join(ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
    removed = "\n".join(ln[1:] for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
    for needle in ("sorted by availability", "is missing (NaT)", "def _gate_text_clock", "naive_clock: str = \"refuse\"", "refuse_naive_clock_time", 'naive_clock="utc"'):
        assert needle in added, needle
    assert "assert (order == np.arange(len(avail))).all()" in removed
    for m in ("latest", "history", "wide", "price", "curve", "funding", "fixing", "slice"):
        assert f"def {m}(" in added, m
