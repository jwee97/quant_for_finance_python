"""Section 5 round-4 independent verification (the verifier did not write the round-3 fixes): numeric / wall-clock / np.str_ time inputs in EVERY time-taking function (integrity, contracts, datalayer,
data.health, adapters, ml.prospective), and timezone-aware input to ml.prospective against the naive-UTC equivalent. Strict xfails pin defects found in round 4 (each names its repro); never weaken them."""
from __future__ import annotations

import datetime as dtm
import random
import warnings

import numpy as np
import pandas as pd
import pytest

from src.data import health as h
from src.ml import prospective as ledger
from src.research import adapters as ad
from src.research import contracts as C
from src.research import datalayer as dl
from src.research import integrity as it
from src.research.pipeline import PipelineRun

warnings.filterwarnings("ignore")
DATES = pd.bdate_range("2030-01-02", periods=40)
YMD = [int(d.strftime("%Y%m%d")) for d in DATES]
NUMERIC_INDEXES = {"int": pd.Index(YMD), "float": pd.Index([float(x) for x in YMD]), "object_int": pd.Index(YMD, dtype=object), "object_float": pd.Index([float(x) for x in YMD], dtype=object)}
CLEAR = "number|not a timestamp|nanoseconds|wall clock|holds numbers"


def _frame(ix):
    return pd.DataFrame({"close": np.linspace(100.0, 101.0, len(ix))}, index=ix)


# ------------------------------------------------------------------------------------------------------------------------------ scalars: every entry point
SCALAR_NUMBERS = [20300228, 20300228.0, np.int64(20300228), np.float64(2.0), True, np.bool_(True)]
SCALAR_WORDS = ["now", "today", "tomorrow", "yesterday", "NOW", " Today ", "Tomorrow\t"]


@pytest.mark.parametrize("f", [lambda v: C.ts(v), lambda v: ledger._ts(v), lambda v: ledger.record_deadline(v), lambda v: ad._ts(v), lambda v: dl._stamp(v)], ids=["C.ts", "ledger._ts", "record_deadline", "adapters._ts", "dl._stamp"])
@pytest.mark.parametrize("v", SCALAR_NUMBERS, ids=lambda v: f"{type(v).__name__}-{v}")
def test_every_scalar_time_entry_point_refuses_numbers(f, v):
    with pytest.raises(ValueError, match="number"):
        f(v)


@pytest.mark.parametrize("f", [lambda v: C.ts(v), lambda v: ledger._ts(v), lambda v: ledger.record_deadline(v), lambda v: ad._ts(v)], ids=["C.ts", "ledger._ts", "record_deadline", "adapters._ts"])
@pytest.mark.parametrize("v", SCALAR_WORDS)
def test_wall_clock_words_are_refused_with_a_clear_error_in_contracts_adapters_and_ledger(f, v):
    with pytest.raises(ValueError, match="wall clock"):
        f(v)


@pytest.mark.parametrize("f", [lambda v: C.ts(v), lambda v: ledger._ts(v), lambda v: ad._ts(v)], ids=["C.ts", "ledger._ts", "adapters._ts"])
def test_np_str_is_accepted_where_the_round3_fix_applied(f):
    assert f(np.str_("2030-02-28")) == pd.Timestamp("2030-02-28")


@pytest.mark.parametrize("v", ["now", "today"])
@pytest.mark.xfail(strict=True, reason="DEFECT (low-medium): datalayer._stamp (used by BitemporalStore.append/as_of, adjust_prices known_at, quality_score as_of, apply_delisting) reads the WALL CLOCK for 'now'/'today': "
                   "BitemporalStore().append('s','e','now','2031-01-01',1.0) is accepted and stamped with today's date, so a stored valid_time / an as_of query differs every time it is run; the round-3 fix covered contracts.ts and ml.prospective._ts only")
def test_datalayer_refuses_wall_clock_words(v):
    with pytest.raises(ValueError, match="wall clock"):
        dl._stamp(v)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): datalayer._stamp(np.str_('2030-02-28')) says 'not a timestamp' for a valid date (pandas rejects the str subclass); contracts.ts and ml.prospective._ts were fixed, datalayer was not")
def test_datalayer_accepts_np_str():
    assert dl._stamp(np.str_("2030-02-28")) == pd.Timestamp("2030-02-28")


# ------------------------------------------------------------------------------------------------------------------------------ data.health: numeric / wall-clock / np.str_ scalars and numeric indexes
@pytest.mark.parametrize("n", [20300228, np.int64(20300228), 20300228.0])
@pytest.mark.xfail(strict=True, reason="DEFECT (low-medium, library only): data.health time arguments are read with pd.Timestamp, so a yyyymmdd NUMBER is 1970 nanoseconds: check_quote(1,2,20300228,'2030-01-02') answers 'stale_quote 1893542400 s old', "
                   "check_series(as_of=20300228), missing_runs(first=20300228) (a 15,657-period 'gap' from 1970), readiness(as_of=20300228) and report(as_of=...) run on the 1970 instant with no refusal (the module is in the verifier's scope: 'every time-taking function ... data/health.py')")
def test_health_scalar_times_refuse_numbers(n):
    refused = 0
    for call in (lambda: h.check_quote(1, 2, n, "2030-01-02"), lambda: h.check_quote(1, 2, "2030-01-02", n), lambda: h.check_series(_frame(DATES), "t", as_of=n, max_age_days=3),
                 lambda: h.missing_runs(DATES, first=n), lambda: h.missing_runs(DATES, last=n)):
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == 5


@pytest.mark.parametrize("word", ["now", "today"])
@pytest.mark.xfail(strict=True, reason="DEFECT (low): data.health.check_quote / check_series(as_of=) / missing_runs(first=) / readiness(as_of=) read the wall clock for 'now'/'today' (a finding such as 'stale_quote 95,617,790 s old' changes every day it is read)")
def test_health_refuses_wall_clock_words(word):
    with pytest.raises(ValueError, match="wall clock"):
        h.check_quote(1, 2, word, "2030-01-02")
    with pytest.raises(ValueError, match="wall clock"):
        h.missing_runs(DATES, first=word)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): data.health.check_quote(1, 2, np.str_('2030-01-02'), '2030-01-03') raises a raw pandas TypeError ('Expected str, got numpy.str_') for a valid date string; same in check_series/missing_runs/readiness/report")
def test_health_accepts_np_str():
    assert h.check_quote(1, 2, np.str_("2030-01-02"), "2030-01-02")[0:0] == []


@pytest.mark.parametrize("kind", list(NUMERIC_INDEXES))
@pytest.mark.xfail(strict=True, reason="DEFECT (medium, library only; the HTTP quality route types dates as strings): data.health.check_series / coverage / missing_runs / check_corporate_actions / report given a frame whose INDEX holds yyyymmdd numbers (int, float, object) "
                   "read it as 1970 nanoseconds and return a verdict: coverage() answers first='1970-01-01', last='1970-01-01', observations=1 for 40 rows and report() carries it; datalayer.quality_score and integrity.* refuse the same frame")
def test_health_refuses_a_numeric_index(kind):
    df = _frame(NUMERIC_INDEXES[kind])
    refused = 0
    for call in (lambda: h.check_series(df, "t"), lambda: h.coverage({"t": df}), lambda: h.missing_runs(df.index), lambda: h.check_corporate_actions(df["close"], None, None), lambda: h.report("d", {"t": df})):
        try:
            call()
        except ValueError:
            refused += 1
    assert refused == 5


# ------------------------------------------------------------------------------------------------------------------------------ integrity / datalayer / adapters: numeric INDEXES and columns
@pytest.mark.parametrize("kind", list(NUMERIC_INDEXES))
def test_integrity_checks_refuse_numeric_price_indexes(kind):
    ix = NUMERIC_INDEXES[kind]
    s = pd.Series(np.linspace(100.0, 101.0, 40), index=ix)
    for call in (lambda: it.stale_prices(s), lambda: it.closed_market(ix), lambda: it.delisting(s, "2030-03-01"), lambda: it.corporate_actions(s)):
        with pytest.raises(ValueError, match=CLEAR):
            call()


@pytest.mark.parametrize("kind", list(NUMERIC_INDEXES))
def test_quality_score_and_vintage_and_snapshot_adapters_refuse_numeric_times(kind):
    ix = NUMERIC_INDEXES[kind]
    with pytest.raises(ValueError, match=CLEAR):
        dl.quality_score(_frame(ix), "t")
    recs = pd.DataFrame({"reference_date": ix[:5], "value": 1.0, "available_at": ix[:5]})
    used = pd.DataFrame({"reference_date": ix[:2], "decision_date": ix[10:12], "value": 1.0})
    with pytest.raises(ValueError, match=CLEAR):
        it.vintage_use(used, recs)
    with pytest.raises(ValueError, match=CLEAR):
        ad.pit_frame_snapshot(pd.DataFrame({"available_at": ix, "v": 1.0}), "2030-03-01", "n")
    with pytest.raises(ValueError, match=CLEAR):
        ad.vintage_snapshot(recs, "2030-03-01", "n")


@pytest.mark.parametrize("kind", list(NUMERIC_INDEXES))
@pytest.mark.xfail(strict=True, reason="DEFECT (low, library only): integrity.alignment(claimed=...) with a numeric (yyyymmdd) claimed INDEX reads it as 1970 and reports 'the joined value is not the latest one available' (a spurious finding, not a refusal); "
                   "the decision_times argument IS refused. The other integrity checks refuse numeric indexes")
def test_alignment_refuses_a_numeric_claimed_index(kind):
    ix = NUMERIC_INDEXES[kind]
    series = {"x": pd.DataFrame({"available_at": DATES, "value": np.linspace(1, 2, 40)})}
    with pytest.raises(ValueError, match=CLEAR):
        it.alignment(series, DATES[5:8], pd.DataFrame({"x": np.linspace(1, 2, 40)[5:8]}, index=ix[5:8]))


@pytest.mark.parametrize("kind", list(NUMERIC_INDEXES) + ["str", "np_str"])
@pytest.mark.xfail(strict=True, reason="DEFECT (low): integrity.survivorship and integrity.truncation_invariance given a price/feature frame whose index is numbers or date STRINGS fail with raw errors ('numpy.int64' object has no attribute 'days'; "
                   "'<' not supported between instances of 'str' and 'Timestamp') instead of the clear ContractError the sibling checks give (stale_prices, closed_market, delisting accept strings and refuse numbers cleanly)")
def test_survivorship_and_truncation_give_clear_errors_for_non_datetime_indexes(kind):
    ix = {**NUMERIC_INDEXES, "str": pd.Index([d.strftime("%Y-%m-%d") for d in DATES]), "np_str": pd.Index([np.str_(d.strftime("%Y-%m-%d")) for d in DATES], dtype=object)}[kind]
    df = _frame(ix)
    for call in (lambda: it.survivorship(pd.DataFrame({"a": df["close"], "b": df["close"]})), lambda: it.truncation_invariance(lambda d: d * 1.0, df, ["2030-02-01"])):
        try:
            call()                                              # a string index may legitimately be accepted (read as dates)...
        except ValueError:
            pass                                                # ...or refused with a clear ValueError;
        # anything else (AttributeError / TypeError) propagates and fails the test


@pytest.mark.parametrize("kind", ["str", "np_str", "dt"])
def test_string_and_datetime_indexes_are_read_as_dates_by_the_integrity_and_quality_checks(kind):
    ix = {"str": pd.Index([d.strftime("%Y-%m-%d") for d in DATES]), "np_str": pd.Index([np.str_(d.strftime("%Y-%m-%d")) for d in DATES], dtype=object), "dt": DATES}[kind]
    s = pd.Series(np.linspace(100.0, 101.0, 40), index=ix)
    assert it.stale_prices(s)["passed"] is True
    assert dl.quality_score(_frame(ix), "t").score == 100.0


# ------------------------------------------------------------------------------------------------------------------------------ timezone-aware input to ml.prospective vs the naive-UTC equivalent
OFFSETS = [0, -300, 540, 60, 600, -180, 330, 780, 840, -720, -210, 345]


def test_prospective_tz_aware_equals_naive_utc_property():
    rng = random.Random(4)
    for _ in range(400):
        naive = pd.Timestamp("2024-01-01") + pd.Timedelta(seconds=rng.randrange(0, 4 * 365 * 86400))
        zone = dtm.timezone(dtm.timedelta(minutes=rng.choice(OFFSETS)))
        aware = naive.tz_localize("UTC").tz_convert(zone)
        assert ledger._ts(aware) == naive
        assert ledger.record_deadline(aware) == ledger.record_deadline(naive)
        assert ledger.commit_key("s", aware, "u", 5) == ledger.commit_key("s", naive, "u", 5)
        created = naive + pd.Timedelta(hours=rng.choice([-5, 5, 30, 100]))
        c_aware = ledger.classify(created, ledger._ts(aware), ledger._ts(aware) + pd.Timedelta(days=1), aware, aware, created - pd.Timedelta(days=1))
        c_naive = ledger.classify(created, naive, naive + pd.Timedelta(days=1), naive, naive, created - pd.Timedelta(days=1))
        assert c_aware == c_naive


def test_prospective_tz_aware_agrees_with_pipeline_run_problems():
    rng = random.Random(9)
    for _ in range(200):
        naive = pd.Timestamp("2024-01-01") + pd.Timedelta(seconds=rng.randrange(0, 4 * 365 * 86400))
        zone = dtm.timezone(dtm.timedelta(minutes=rng.choice(OFFSETS)))
        aware = naive.tz_localize("UTC").tz_convert(zone)
        rec_naive = naive + pd.Timedelta(seconds=rng.choice([-3600, 86400, 4 * 86400, 5 * 86400 + 1]))
        rec_aware = rec_naive.tz_localize("UTC").tz_convert(zone)
        out = []
        for dec, rec in ((aware, rec_aware), (naive, rec_naive)):
            run = PipelineRun("r", dec, mode="prospective")
            run.add("data", "d", naive - pd.Timedelta(days=1), recorded_at=rec)
            run.add("outcomes", "o", naive + pd.Timedelta(days=12), parents=["d"], recorded_at=naive + pd.Timedelta(days=13))
            out.append(run.problems())
        assert out[0] == out[1]


@pytest.mark.parametrize("bad", [object(), [1], {"a": 1}, "not a date", "", float("nan"), None, pd.NaT, pd.Timedelta(1), np.array([1])])
def test_ledger_ts_refuses_non_time_objects_with_a_ledger_error(bad):
    with pytest.raises(ledger.LedgerError):
        ledger._ts(bad)


# ------------------------------------------------------------------------------------------------------------------------------ look-ahead guards that PASS when a date is a number
@pytest.mark.parametrize("kind", ["int_column", "int_index", "float_column"])
@pytest.mark.xfail(strict=True, reason="DEFECT (medium, library only): integrity.provenance_match reads date_col with pd.DatetimeIndex(frame[date_col]): a yyyymmdd NUMBER is 1970 ns, so data running to 2030-05-01 against available_through 2030-02-01 PASSES (passed=True); "
                   "a numeric (or string) frame INDEX is silently not examined at all (idx=None, no finding, passed=True). Repro: provenance_match(snap, pd.DataFrame({'d':[20300101,20300301,20300501],'x':[1.,2.,3.]}), date_col='d')['passed'] is True")
def test_provenance_match_does_not_pass_a_look_ahead_when_dates_are_numbers(kind):
    df = pd.DataFrame({"d": [20300101, 20300301, 20300501], "x": [1.0, 2.0, 3.0]})
    snap = C.DataSnapshot(snapshot_id="s", as_of="2030-02-01", universe=("A",), fields=("x",), provenance=C.Provenance(source="simulated", available_through="2030-02-01"))
    try:
        if kind == "int_index":
            res = it.provenance_match(snap, df.set_index("d"))
        else:
            res = it.provenance_match(snap, df.assign(d=df["d"].astype(float)) if kind == "float_column" else df, date_col="d")
    except ValueError:
        return                                              # refusing a numeric date is a fix too
    assert res["passed"] is False


@pytest.mark.parametrize("n", [20300228, np.int64(20300228), 20300228.0])
@pytest.mark.xfail(strict=True, reason="DEFECT (medium, library only): data.health.check_point_in_time(period_end=[20300228], available=['2030-01-01']) returns [] -- the number is read as 1970 ns, so a figure stamped available 2030-01-01 for a period ending 2030-02-28 "
                   "(look-ahead) is NOT flagged 'available_before_period_end'; the same guard run on ISO strings flags it. A false pass of an availability guard, the class of defect that failed S05.1.03 in round 3 (vintage_use)")
def test_check_point_in_time_does_not_pass_a_look_ahead_when_a_period_end_is_a_number(n):
    iso = h.check_point_in_time(["2030-02-28"], ["2030-01-01"])
    assert [f.check for f in iso] == ["available_before_period_end"]
    try:
        out = h.check_point_in_time([n], ["2030-01-01"])
    except ValueError:
        return
    assert [f.check for f in out] == ["available_before_period_end"]


@pytest.mark.parametrize("kind", ["int", "float", "str"])
@pytest.mark.xfail(strict=True, reason="DEFECT (low): adapters.forecasts_from_panel with a numeric or date-STRING panel index reads it as 1970 / does not convert it and fails with a raw KeyError ('Timestamp(1970-01-01 00:00:00.020300102)') instead of an AdapterError; "
                   "a DatetimeIndex works. (The HTTP route builds the panel itself from typed dates.)")
def test_forecasts_from_panel_gives_an_adapter_error_for_a_non_datetime_panel_index(kind):
    ix = {"int": pd.Index([20300102]), "float": pd.Index([20300102.0]), "str": pd.Index(["2030-01-02"])}[kind]
    try:
        out = ad.forecasts_from_panel(pd.DataFrame({"A": [1.0], "B": [2.0]}, index=ix), "2030-03-01", 5, "m", C.Provenance(source="simulated"), assumptions=["score is a rank"])
    except ad.AdapterError:
        return
    assert kind == "str" and out[0].as_of == pd.Timestamp("2030-03-01")                # a string index may legitimately be read as dates; a number must be an AdapterError, a KeyError never is
