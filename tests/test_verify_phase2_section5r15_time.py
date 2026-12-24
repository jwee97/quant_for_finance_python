"""Section 5 round 15 (independent verifier): new evasions of the round-14 time contract (S05.1.03), the pipeline recorded-before-as-of rule, and provenance / lineage (S05.1.05). Synthetic data only.

Controls (ordinary assertions) hold the hostile battery over many entry points; every defect found is a strict xfail pin that fails under --runxfail for the stated reason."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.marketdata.adapters import events_from_prices
from src.marketdata.storage import MarketStore
from src.marketdata.store import PointInTimeStore
from src.research import datalayer as dl
from src.research import integrity as ri
from src.research import pipeline as pl
from src.research.contracts import ts

ROOT = Path(__file__).resolve().parents[1]
BAD = {
    "int0": 0, "int1": 1, "neg1": -1, "ymd_int": 20200101, "ymd_float": 20200101.0, "True": True, "np_int64": np.int64(5), "np_bool": np.bool_(True), "nan": float("nan"), "inf": float("inf"), "-inf": float("-inf"),
    "NaT": pd.NaT, "np_NaT": np.datetime64("NaT"), "bytes": b"2020-01-01", "bytearray": bytearray(b"2020-01-01"), "bad_13_45": "2020-13-45", "1e3": "1e3", "str_NaT": "NaT", "str_nat": "nat",
    "now": "now", "today": "today", "NOW_sp": " NOW ", "Today": "Today", "tomorrow": "tomorrow", "period": pd.Period("2020-01"), "td": pd.Timedelta("1D"), "np_td": np.timedelta64(1, "D"), "py_td": pd.Timedelta(1, "D").to_pytimedelta(),
    "hour25": "2020-01-01T25:00", "feb30": "2020-02-30", "tz+25": "2020-01-01T00:00:00+25:00", "epoch_str": "1577836800", "float_ts": 1.5e9, "large_int": 2 ** 70, "empty": "", "ws": "   ", "comma": "2020-01-01,2020-02-01",
    "dict": {"a": 1}, "time": pd.Timestamp("2020-01-01 10:00").time(),
}
_D = pd.date_range("2020-01-01", periods=30, freq="B")
_PX = pd.DataFrame({"AAA": np.linspace(10, 12, 30)}, index=_D)


def _refused(fn, values):
    """The names of the hostile values the callable ACCEPTED (it should accept none)."""
    out = []
    for name, v in values.items():
        try:
            fn(v)
        except (ValueError, TypeError):
            continue
        out.append(name)
    return out


def _bt():
    return dl.BitemporalStore()


def _ms():
    d = Path(tempfile.mkdtemp())
    store = MarketStore(d)
    key = store.key("p", "equity", "AAA")
    store.upsert_bars(key, pd.DataFrame({"close": np.linspace(10, 12, 30), "open": 1.0, "high": 1.0, "low": 1.0, "volume": 1.0}, index=_D))
    return store, key


ENTRIES = {
    "ts": lambda v: ts(v),
    "BitemporalStore.append.known": lambda v: _bt().append("s", "e", "2000-01-01", v, 1.0),
    "BitemporalStore.append.valid": lambda v: _bt().append("s", "e", v, "2030-01-01", 1.0),
    "BitemporalStore.as_of.known_at": lambda v: _bt().as_of("s", "e", v),
    "BitemporalStore.as_of.valid_from": lambda v: _bt().as_of("s", "e", "2030-01-01", valid_from=v),
    "FeatureStore.put.known": lambda v: dl.FeatureStore().put("n", "v", "e", "2000-01-01", v, 1.0),
    "PipelineRun.decision_time": lambda v: pl.PipelineRun("r", v),
    "PipelineRun.add.as_of": lambda v: pl.PipelineRun("r", "2024-03-04").add("data", "d", v),
    "PipelineRun.add.recorded_at": lambda v: pl.PipelineRun("r", "2024-03-04").add("data", "d", "2024-03-01", recorded_at=v),
    "MarketStore.read_bars.start": lambda v: (_ms()[0].read_bars(_ms()[1], start=v) if not (isinstance(v, str) and not v.strip()) else (_ for _ in ()).throw(ValueError("empty means unbounded"))),
    "PointInTimeStore.latest": lambda v: PointInTimeStore(events_from_prices(_PX)).latest("AAA", "bar", v),
    "PointInTimeStore.history.since": lambda v: PointInTimeStore(events_from_prices(_PX)).history("AAA", "bar", "close", "2020-02-01", since=v),
    "integrity.survivorship.start": lambda v: ri.survivorship(_PX, start=v),
    "integrity.delisting.delist_date": lambda v: ri.delisting(_PX["AAA"], delist_date=v),
    "DatasetVersions.commit.known_at": lambda v: dl.DatasetVersions(tempfile.mkdtemp()).commit("d", _PX, known_at=v),
}


@pytest.mark.parametrize("name", sorted(ENTRIES))
def test_control_the_hostile_time_battery_is_refused_at_this_entry(name):
    accepted = _refused(ENTRIES[name], BAD)
    assert accepted == [], f"{name} accepted {accepted}"


# ------------------------------------------------------------------------------------------------------------------------------ defects (pins)
@pytest.mark.xfail(strict=True, reason="AMBIGUOUS-DATE-ORDER: ts('01/02/2020') is read month-first (2020-01-02) while ts('13/02/2020') is read day-first (2020-02-13): the order of a slash date depends on the VALUE, so '03/04/2020' "
                   "silently becomes March 4 for a day-first writer (a months-off as_of / known_at); an ambiguous slash date must be refused")
def test_pin_an_ambiguous_slash_date_is_refused_not_guessed():
    a, b = ts("13/02/2020"), None
    assert a == pd.Timestamp("2020-02-13")                          # control: unambiguous day-first is read as such
    with pytest.raises((ValueError, TypeError)):
        ts("01/02/2020")


@pytest.mark.xfail(strict=True, reason="NAIVE-CLOCK-AT-STRICT-STORE: BitemporalStore.append(known_time='2020-01-01 10:30') and PitUniverse.record(known=...) read a zone-less clock time as UTC (only instruments.master "
                   "calls refuse_naive_clock_time); the module's own docstring says that can make a datum look known hours earlier than it was")
@pytest.mark.parametrize("value", ["2020-01-01 10:30", "2021-11-07 01:30"])
def test_pin_a_zone_less_clock_time_is_refused_as_a_knowledge_time_of_the_bitemporal_store(value):
    with pytest.raises((ValueError, TypeError)):
        _bt().append("s", "e", "2000-01-01", value, 1.0)


def _prospective_run_with_pre_recorded_outcome():
    r = pl.PipelineRun("r", "2024-03-04", mode="prospective")
    r.add("data", "d", "2024-03-01", recorded_at="2024-03-01 12:00")
    r.add("forecasts", "f", "2024-03-04", parents=("d",), recorded_at="2024-03-02")
    r.add("outcomes", "o", "2024-03-10", parents=("f",), recorded_at="2024-03-02 01:00")           # realised 03-10, 'recorded' eight days earlier
    return r


@pytest.mark.xfail(strict=True, reason="PROSPECTIVE-EXEMPTION-TOO-WIDE: the recorded_at < as_of rule is skipped for EVERY stage of a prospective run, so an outcome realised on 2024-03-10 but 'recorded' on 2024-03-02 "
                   "gives problems() == []: only the stages that describe the decision still to come may be recorded ahead of their as_of")
def test_pin_a_prospective_run_cannot_record_an_outcome_before_it_was_realised():
    assert _prospective_run_with_pre_recorded_outcome().problems() != []


def test_control_the_same_pre_recorded_outcome_is_a_problem_in_a_batch_run():
    r = pl.PipelineRun("r", "2024-03-04")
    r.add("data", "d", "2024-03-01", recorded_at="2024-03-02")
    r.add("forecasts", "f", "2024-03-04", parents=("d",), recorded_at="2024-03-04")
    r.add("outcomes", "o", "2024-03-10", parents=("f",), recorded_at="2024-03-05")
    assert any("recorded at" in p and "before the moment" in p for p in r.problems())


def test_control_a_batch_stage_without_recorded_at_is_not_flagged_by_the_recorded_rule_but_a_future_dated_one_is_look_ahead():
    r = pl.PipelineRun("r", "2024-03-04")
    r.add("data", "d", "2024-03-10")
    assert any("look-ahead" in p for p in r.problems())


def test_control_the_mode_and_decision_time_are_fixed_after_construction():
    r = pl.PipelineRun("r", "2024-03-04")
    with pytest.raises(AttributeError):
        r.mode = "prospective"
    with pytest.raises(AttributeError):
        r.decision_time = pd.Timestamp("2030-01-01")


@pytest.mark.xfail(strict=True, reason="LINEAGE-AVAILABILITY-LAUNDERING: DatasetVersions.commit(child, parent=<stamped version>, known_at=None) is accepted and stores known_at=None, so a derived dataset has no availability "
                   "stamp although its parent was known at 2020-01-10 (the parent/child ordering check only runs when a stamp is given)")
def test_pin_a_child_of_a_stamped_version_cannot_drop_the_availability_stamp():
    dv = dl.DatasetVersions(tempfile.mkdtemp())
    fr = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2020-01-01", periods=3))
    parent = dv.commit("d", fr, known_at="2020-01-10")
    try:
        child = dv.commit("d", fr * 3, parent=parent["version"], known_at=None)
    except (dl.DataLayerError, ValueError):
        return
    assert child["known_at"] is not None and pd.Timestamp(child["known_at"]) >= pd.Timestamp(parent["known_at"])


_NAT_SCRIPT = textwrap.dedent("""
    import sys, numpy as np, pandas as pd
    sys.path.insert(0, %r)
    from src.marketdata.adapters import events_from_prices
    from src.marketdata.store import PointInTimeStore
    D = pd.date_range('2020-01-01', periods=5, freq='B')
    ev = events_from_prices(pd.DataFrame({'AAA': np.linspace(10, 12, 5)}, index=D))
    e = ev.copy(); e['available_at'] = e['available_at'].astype(object); e.iat[2, e.columns.get_loc('available_at')] = pd.NaT
    try:
        PointInTimeStore(e)
    except (ValueError, TypeError):
        print('REFUSED-DOMAIN')
    except AssertionError:
        print('ASSERTION')
    else:
        print('BUILT')
""")


@pytest.mark.xfail(strict=True, reason="ASSERT-AS-GUARD: PointInTimeStore with a NaT available_at is refused only by an `assert` on sort order (an AssertionError, not a domain error) and is BUILT under `python -O`: "
                   "a missing availability time must be refused explicitly")
def test_pin_a_missing_availability_time_is_refused_with_a_domain_error_even_under_python_O():
    outs = []
    for flags in ([], ["-O"]):
        r = subprocess.run([sys.executable, *flags, "-c", _NAT_SCRIPT % str(ROOT)], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
        outs.append(r.stdout.strip())
    assert outs == ["REFUSED-DOMAIN", "REFUSED-DOMAIN"], outs


# ------------------------------------------------------------------------------------------------------------------------------ provenance / lineage controls
def _versions():
    dv = dl.DatasetVersions(tempfile.mkdtemp())
    fr = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2020-01-01", periods=3))
    return dv, fr, dv.commit("d", fr, known_at="2020-01-10")


def test_control_a_clean_version_verifies_and_the_same_content_is_the_same_version():
    dv, fr, m = _versions()
    assert dv.verify("d", m["version"])["ok"] is True
    assert dv.commit("d", fr, known_at="2020-01-10")["version"] == m["version"]
    assert dv.commit("d", fr, known_at="2018-01-01")["known_at"] == m["known_at"]                 # the earlier recorded stamp is never rewritten by a re-commit


def test_control_an_edited_stamp_with_the_seal_kept_or_edited_data_bytes_is_detected():
    import json
    import os
    dv, fr, m = _versions()
    d = dv._dir("d", m["version"])
    mp = d / "manifest.json"
    os.chmod(mp, 0o644)
    body = json.loads(mp.read_text())
    original = json.dumps(body)
    body["known_at"] = "2019-01-01T00:00:00.000Z"
    mp.write_text(json.dumps(body))
    assert dv.verify("d", m["version"])["ok"] is False
    mp.write_text(original)
    p = d / "data.parquet"
    os.chmod(p, 0o644)
    raw = p.read_bytes()
    p.write_bytes(raw[:-5] + b"\x00" * 5)
    assert dv.verify("d", m["version"])["ok"] is False
    p.write_bytes(raw)
    assert dv.verify("d", m["version"])["ok"] is True


def test_control_a_child_cannot_be_known_before_its_parent_even_through_a_zone_offset():
    dv, fr, m = _versions()
    for stamp in ("2020-01-01", "2020-01-10T00:00:00+05:00"):
        with pytest.raises(dl.DataLayerError):
            dv.commit("d", fr * 2, parent=m["version"], known_at=stamp)


def test_control_a_child_verification_fails_when_the_parent_data_were_altered():
    import os
    dv, fr, m = _versions()
    child = dv.commit("d", fr * 2, parent=m["version"], known_at="2020-01-11")
    p = dv._dir("d", m["version"]) / "data.parquet"
    os.chmod(p, 0o644)
    p.write_bytes(p.read_bytes()[:-5] + b"\x00" * 5)
    assert dv.verify("d", child["version"])["ok"] is False


def test_control_the_dataset_hash_separates_distinct_instants_and_dtypes_but_not_a_pure_timezone_relabel():
    from src.ml.provenance import frame_hash
    base = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2020-01-01", periods=3))
    h = lambda f: frame_hash(f)["sha256"]
    assert h(base.tz_localize("America/New_York")) != h(base)                                         # same wall clock, different instants: distinct
    assert h(base.tz_localize("UTC").tz_convert("America/New_York")) == h(base)                       # same instants relabelled: the same identity
    assert h(base.set_axis(base.index + pd.Timedelta(1, "ns"))) != h(base)
    assert h(base.astype("float32")) != h(base) and h(base.iloc[::-1]) != h(base)
    assert h(pd.DataFrame({"a": [1.0 + 2.2e-16]})) != h(pd.DataFrame({"a": [1.0]}))


def test_control_provenance_and_mutation_checks_refuse_hostile_dates_and_detect_changed_data():
    from src.ml.provenance import frame_hash
    h = frame_hash(_PX)["sha256"]
    assert ri.dataset_mutation(_PX, h)["passed"] is True
    changed = _PX.copy()
    changed.iloc[3, 0] += 1e-9
    assert ri.dataset_mutation(changed, h)["passed"] is False
    for bad in (20200101, True, "now", pd.NaT, float("nan")):
        with pytest.raises((ValueError, TypeError)):
            ri.survivorship(_PX, start=bad)
