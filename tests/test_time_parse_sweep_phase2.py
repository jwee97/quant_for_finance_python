"""Extra time-input battery for the Phase II time-taking functions probed in tests/test_time_parse_sweep.py (dataplatform.revisions / temporal, instruments.master).

The sweep feeds numbers, booleans and wall-clock words. This file adds (1) a control: every probe ACCEPTS a valid value (so a probe that raises ValueError for an unrelated fixture reason cannot pass the sweep
vacuously), (2) NaT / '' / garbage / nan / inf / unparseable text / lists, and (3) regressions for the two defects the probes found."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import revisions as drv
from src.instruments import master as im
from tests import test_time_parse_sweep as sw

warnings.filterwarnings("ignore")
PREFIXES = ("src.dataplatform.temporal", "src.dataplatform.revisions", "src.instruments.master")
CASES = [(k, p) for k, p in sw.DISCOVERED if k.startswith(PREFIXES)]
GOOD = {"as_of": "2005-01-01", "known_at": "2030-06-01", "effective": "2010-01-01", "valid_from": "2001-01-01", "valid_to": "2002-01-01", "expiry": "2030-02-28", "valid_time": "2030-01-02T00:00:00Z"}
UNPARSEABLE = [pd.NaT, np.datetime64("NaT"), "", "   ", "garbage", float("nan"), float("inf"), -float("inf"), "2030-13-45", "2030-02-30", [], {}, b"2030-01-01", pd.Timedelta(days=1), 2 ** 70]
# the temporal record has one valid time per field, so the control value is a zoned instant
ZONED = "2030-01-04T00:00:00Z"
# probes whose control call needs a particular order (known_at after the instrument / the terminal event); the control values below satisfy it
GOOD_BY_KEY = {"src.dataplatform.revisions:RevisionStore.append|known_time": "2030-01-05", "src.dataplatform.revisions:RevisionStore.append|valid_time": "2030-01-04",
               "src.dataplatform.revisions:RevisionStore.append|received_at": "2030-01-06", "src.dataplatform.revisions:RevisionStore.append_many|received_at": "2030-01-06",
               "src.instruments.master:InstrumentMaster.change_identifier|effective": "2010-01-01", "src.instruments.master:InstrumentMaster.change_identifier|known_at": "2009-12-01",
               "src.instruments.master:InstrumentMaster.delist|known_at": "2010-01-01", "src.instruments.master:InstrumentMaster.add_instrument|known_at": "2001-01-01",
               "src.instruments.master:delisting_policy|known_at": "2030-01-01", "src.instruments.master:InstrumentMaster.add_identifier|valid_from": "2001-01-01", "src.instruments.master:InstrumentMaster.add_identifier|known_at": "2001-01-01",
               "src.instruments.master:InstrumentMaster.add_identifier|valid_to": "2002-01-01", "src.instruments.master:import_security_master_rows|known_at": "2001-01-01"}
OPTIONAL = {"known_at", "valid_to", "valid_from", "received_at", "valid_end", "event_time", "valid_time", "publication_time", "receipt_time", "available_time", "revision_time", "ingestion_time", "known_time"}


def _good(key, param):
    if f"{key}|{param}" in GOOD_BY_KEY:
        return GOOD_BY_KEY[f"{key}|{param}"]
    return ZONED if key.startswith("src.dataplatform.temporal") else GOOD.get(param, "2030-01-05")


def test_the_new_probes_exist():
    assert len(CASES) >= 40 and all(k in sw.PROBES for k, _ in CASES)


@pytest.mark.parametrize("key,param", CASES, ids=lambda x: str(x).replace("src.", ""))
def test_control_every_probe_accepts_a_valid_time(key, param):
    sw.PROBES[key](param, _good(key, param))                                  # no exception: the probe's other arguments are valid, so a refusal in the sweep is a refusal of the TIME


@pytest.mark.parametrize("key,param", CASES, ids=lambda x: str(x).replace("src.", ""))
def test_unparseable_times_are_refused_with_a_value_error(key, param):
    for bad in UNPARSEABLE:
        for value in sw._variants(param, bad):
            with pytest.raises(ValueError):
                sw.PROBES[key](param, value)


@pytest.mark.parametrize("key,param", [c for c in CASES if "InstrumentMaster" in c[0] or c[0].endswith(("occ_symbol", "universe_events", "universe_announcements"))], ids=lambda x: str(x).replace("src.", ""))
def test_a_naive_clock_time_is_refused_not_read_as_utc(key, param):
    for bad in ("2030-01-04 10:00:00", "2030-01-04T10:00:00", pd.Timestamp("2030-01-04 10:00"), pd.Timestamp("2030-01-04 10:00").to_pydatetime()):
        with pytest.raises(ValueError):
            sw.PROBES[key](param, bad)


def test_revision_store_reads_a_naive_clock_time_as_utc_by_documented_convention(tmp_path):
    """OBSERVATION, not changed: RevisionStore reads a zone-less clock time as UTC (the raw store / bitemporal-store convention; tests/test_dataplatform_revisions.py relies on it). Unlike InstrumentMaster and
    TemporalRecord, which refuse it, a New York wall time given without a zone would look known five hours early. Pinned so a change is deliberate (open item for the owner / ADR-0001 'naive="utc"' path)."""
    s = drv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    assert s.append("EURUSD", "2030-01-03", "2030-01-03 10:00", 1.1).known_time == "2030-01-03T10:00:00.000Z"
    assert s.append("EURUSD", "2030-01-04", "2030-01-04T10:00:00-05:00", 1.2).known_time == "2030-01-04T15:00:00.000Z"


def test_occ_symbol_uses_the_expiry_date_as_written_not_its_utc_date():
    """Defect found by the sweep battery: 2030-02-28T23:00:00-05:00 was converted to UTC (2030-03-01) and the symbol carried the wrong expiry (300301)."""
    for e in ("2030-02-28", "2030-02-28T23:00:00-05:00", "2030-02-28T23:00:00Z", pd.Timestamp("2030-02-28 23:00", tz="America/New_York")):
        assert im.occ_symbol("AAPL", e, "C", 150.0) == "AAPL  300228C00150000"
    with pytest.raises(ValueError):
        im.occ_symbol("AAPL", "2030-02-28T23:00:00", "C", 150.0)                                # naive clock time: no zone, so no date


def test_aware_offsets_are_converted_not_dropped():
    m = im.InstrumentMaster()
    a = m.add_instrument("equity", "I", "2000-01-01T10:00:00+02:00")                          # 08:00Z
    with pytest.raises(ValueError, match="before its instrument"):
        m.add_identifier(a, "ticker", "AAA", "2000-01-01", known_at="2000-01-01T07:59:00Z")
    assert m.add_identifier(a, "ticker", "AAA", "2000-01-01", known_at="2000-01-01T08:00:00Z").known_at.startswith("2000-01-01T08:00:00")


def test_stored_records_refuse_a_time_that_is_not_an_instant_instead_of_carrying_it():
    """The record dataclasses are rebuilt from stored payloads; a garbage time in a payload is now refused where the record is built (it used to be carried silently and fail later, or never)."""
    with pytest.raises(ValueError):
        im.Instrument("INS-1", "equity", "I", "garbage", 0)
    with pytest.raises(ValueError):
        im.IdentifierAssertion(0, "INS-1", "ticker", "AAA", "", "2000-01-01T00:00:00Z", "garbage", "2000-01-01T00:00:00Z")
    with pytest.raises(drv.RevisionError):
        drv.Revision("ecb", "euro_fx_reference_rates", "x", "2030-01-02T00:00:00.000Z", "now", 0, None, 1.0, "", "0" * 64, "f")
    ok = im.IdentifierAssertion(0, "INS-1", "ticker", "AAA", "", "2000-01-01T00:00:00Z", None, "2000-01-01T00:00:00Z")
    assert ok.valid_to is None


def test_a_stored_revision_with_a_garbage_time_is_reported_as_corruption(tmp_path):
    s = drv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    with pytest.raises(drv.RevisionCorruption):
        s._check_body({"schema": 1, "kind": "revision", "provider": "ecb", "dataset": "euro_fx_reference_rates", "series": "x", "valid_time": "garbage", "known_time": "2030-01-02T00:00:00.000Z", "seq": 0, "prev": None,
                       "value": 1.0, "source": ""}, "a" * 64, "f", {"series": "x", "valid_time": "garbage", "seq": 0}, {"valid_time": "garbage", "known_time": "2030-01-02T00:00:00.000Z", "revision": 0})
