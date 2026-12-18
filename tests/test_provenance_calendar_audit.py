"""Audit of two rows that pre-dated this workstream: S5.1.05 data provenance and lineage (``ml.provenance``, ``assets.provenance``, ``research.contracts.Provenance``) and S5.1.09 exchange calendars and trading sessions
(``instruments.calendars``). Each test states what is covered; the last tests record what is NOT (early closes, ad-hoc closures, non-US/EU exchanges), so the limitation is executable, not just written."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.assets import provenance as ap
from src.instruments.calendars import get_calendar, joint_calendar
from src.ml import provenance as mp
from src.research import contracts as C
from src.research import integrity as it


# ------------------------------------------------------------------------------------------------------------------------------ S5.1.05 provenance and lineage
def frame():
    return pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [3, 4, 5]}, index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))


def test_the_content_hash_is_sensitive_to_every_part_of_the_data():
    base = mp.frame_hash(frame())["sha256"]
    assert mp.frame_hash(frame())["sha256"] == base                                               # deterministic
    f = frame(); f.iloc[0, 0] += 1e-12                                                            # a change in the 12th decimal
    assert mp.frame_hash(f)["sha256"] != base
    assert mp.frame_hash(frame().rename(columns={"a": "c"}))["sha256"] != base                    # a column name
    assert mp.frame_hash(frame()[["b", "a"]])["sha256"] != base                                   # column order
    g = frame(); g.index = g.index + pd.Timedelta(days=1)
    assert mp.frame_hash(g)["sha256"] != base                                                     # the index
    assert mp.frame_hash(frame().astype({"b": float}))["sha256"] != base                          # dtype
    assert mp.frame_hash(frame().iloc[:2])["sha256"] != base                                      # a dropped row
    nan1, nan2 = frame(), frame()
    nan2.iloc[2, 0] = float("nan")
    assert mp.frame_hash(nan1)["sha256"] == mp.frame_hash(nan2)["sha256"]                          # one bit pattern for every NaN
    assert mp.frame_hash(None)["sha256"] is None


def test_dataset_manifest_and_input_manifest_change_when_one_past_price_changes():
    from src.ml import config as mc, datasets as ds
    from tests.ml_helpers import make_bundle

    b = make_bundle(5, 420)
    cfg = mc.experiment_config({"dataset": {"feature_groups": ["price", "momentum"], "target": "fwd_ret_5", "horizon": 5}}, defaults=mc.DEFAULTS)
    d = ds.build_dataset(b, cfg["dataset"], "audit", [], {"source": "simulated"})
    m1 = mp.dataset_manifest(d)
    assert mp.dataset_manifest(d)["data_hash"] == m1["data_hash"]
    d.prices.iloc[10, 0] *= 1.0000001
    assert mp.dataset_manifest(d)["data_hash"] != m1["data_hash"]
    i1 = mp.input_manifest(b)
    b.prices.iloc[3, 1] *= 1.0000001
    assert mp.input_manifest(b)["sha256"] != i1["sha256"]


def test_lineage_comparison_names_the_component_that_differs():
    base = {"identity": "i1", "data": {"data_hash": "d"}, "code": {"sha256": "c"}, "config": {"hash": "k"}, "seeds": {"seed": 1}, "features": {"hash": "f"}, "folds": {"hash": "o"}, "output_contract": {"hash": None}, "environment": {"sha256": "e"}}
    other = {**base, "identity": "i2", "data": {"data_hash": "d2"}}
    r = mp.compare(base, other)
    assert not r["same_identity"] and r["differs"] == ["data"]
    env = {**base, "environment": {"sha256": "e2"}}
    r2 = mp.compare(base, env)
    assert r2["same_identity"] and r2["environment_differs"]                                       # the environment is listed but is not part of the identity
    assert mp.mapping_hash({"b": 1, "a": 2}) == mp.mapping_hash({"a": 2, "b": 1}) and mp.mapping_hash({"a": 1}) != mp.mapping_hash({"a": 2})


def test_source_labels_distinguish_simulated_historical_and_prospective_data():
    assert ap.kind_of("simulated") == "synthetic" and ap.kind_of("platform") == "historical_observed" and ap.kind_of("downloaded") == "observed_delayed" and ap.kind_of("user_file") == "historical_observed"
    sim = ap.build({"prices": "simulated"}, as_of="2020-01-02", now="2024-01-01")
    assert sim["kind"] == "synthetic" and any("not evidence" in w for w in sim["warnings"]) and sim["freshness"] == "not_applicable"
    mixed = ap.build({"prices": "platform", "chain": "simulated"}, as_of="2020-01-02", now="2024-01-01")
    assert mixed["kind"] == "mixed" and any("synthetic" in w for w in mixed["warnings"])
    delayed = ap.build({"q": "downloaded"}, observed_at="2024-01-01 10:00", now="2024-01-03 10:00")
    assert delayed["freshness"] == "stale" and delayed["age_hours"] == pytest.approx(48.0)
    none = ap.build({"x": "unavailable"})
    assert none["kind"] == "unavailable"                                                          # a missing source is never replaced silently


def test_the_contract_provenance_enforces_time_order_and_a_hash_for_real_data():
    with pytest.raises(C.ContractError, match="before it was observed"):
        C.Provenance(source="platform", observed_through="2020-02-01", available_through="2020-01-01")
    with pytest.raises(C.ContractError, match="source must be"):
        C.Provenance(source="the internet")
    with pytest.raises(C.ContractError, match="content hash"):
        C.DataSnapshot(snapshot_id="s", as_of="2020-03-01", universe=("A",), fields=("x",), provenance=C.Provenance(source="user_file"))
    f = frame()
    snap = C.DataSnapshot(snapshot_id="s", as_of="2020-03-01", universe=("A",), fields=("a", "b"), provenance=C.Provenance(source="platform", content_hash=mp.frame_hash(f)["sha256"], observed_through="2020-01-06", available_through="2020-01-06"))
    assert it.provenance_match(snap, f)["passed"]
    g = f.copy(); g.iloc[1, 1] = 99                                                               # data changed after the snapshot was declared
    r = it.provenance_match(snap, g)
    assert not r["passed"] and "hash" in r["findings"][0]["problem"]
    assert not it.provenance_match(snap, f.rename(columns={"b": "z"}))["passed"]                  # declared field missing
    late = f.copy(); late.index = late.index + pd.Timedelta(days=30)
    assert any("available_through" in x["problem"] for x in it.provenance_match(snap, late, recomputed_hash=snap.provenance.content_hash)["findings"])      # data dated after the declared availability


# ------------------------------------------------------------------------------------------------------------------------------ S5.1.09 calendars and sessions
@pytest.mark.parametrize("year,n", [(2019, 252), (2020, 253), (2021, 252), (2022, 251), (2023, 250), (2024, 252)])
def test_us_calendar_matches_the_published_number_of_nyse_trading_days(year, n):
    assert len(get_calendar("US").business_days(f"{year}-01-01", f"{year}-12-31")) == n


def test_us_observance_rules_on_the_cases_that_differ():
    us = get_calendar("US")
    assert not us.is_business_day("2020-07-03") and us.is_business_day("2020-07-06")             # 4 July 2020 is a Saturday: observed on Friday 3 July
    assert not us.is_business_day("2021-07-05")                                                   # 4 July 2021 is a Sunday: observed on Monday
    assert us.is_business_day("2021-12-31")                                                       # 1 Jan 2022 is a Saturday: NYSE did not close on the Friday before
    assert not us.is_business_day("2021-12-24") and not us.is_business_day("2020-04-10")          # Christmas observed; Good Friday
    assert us.is_business_day("2021-06-18") and not us.is_business_day("2022-06-20")              # Juneteenth is a holiday from 2022 only


def test_target_and_london_holidays_and_joint_calendars():
    t = get_calendar("TARGET")
    closed = [str(d.date()) for d in pd.date_range("2021-01-01", "2021-12-31") if d.weekday() < 5 and not t.is_business_day(d)]
    assert closed == ["2021-01-01", "2021-04-02", "2021-04-05"]                                    # 1 May, 25 and 26 December 2021 fall on a weekend
    assert not t.is_business_day("2020-05-01") and not t.is_business_day("2022-12-26")                  # Labour Day (a Friday in 2020) and the 26th
    g = get_calendar("GBLO")
    assert not g.is_business_day("2022-08-29") and not g.is_business_day("2022-12-27") and g.is_business_day("2022-11-24")      # summer bank holiday; boxing day substitute; US Thanksgiving is an ordinary day in London
    j = joint_calendar("US", "TARGET")
    assert not j.is_business_day("2020-11-26") and not j.is_business_day("2021-04-05") and j.is_business_day("2020-11-27")                  # a day is open only if open in every member
    assert j.name == "US+TARGET" and j.members == ("TARGET", "US")


def test_business_day_conventions_and_arithmetic():
    us = get_calendar("US")
    assert us.adjust("2020-07-04", "following") == pd.Timestamp("2020-07-06") and us.adjust("2020-07-04", "preceding") == pd.Timestamp("2020-07-02")
    assert us.adjust("2020-05-30", "modified_following") == pd.Timestamp("2020-05-29")           # following would cross the month end: reverse
    assert us.add_business_days("2020-07-02", 1) == pd.Timestamp("2020-07-06") and us.add_business_days("2020-07-06", -1) == pd.Timestamp("2020-07-02")
    assert us.business_days_between("2020-07-01", "2020-07-08") == 4
    with pytest.raises(ValueError):
        us.adjust("2020-07-04", "whenever")
    with pytest.raises(KeyError):
        get_calendar("XTKS")


def test_session_bounds_follow_daylight_saving_in_the_exchange_time_zone():
    us = get_calendar("US")
    assert us.session_bounds("2020-03-06") == (pd.Timestamp("2020-03-06 14:30"), pd.Timestamp("2020-03-06 21:00"))      # EST: UTC-5
    assert us.session_bounds("2020-03-09") == (pd.Timestamp("2020-03-09 13:30"), pd.Timestamp("2020-03-09 20:00"))      # EDT from 8 March 2020: UTC-4
    assert us.session_bounds("2020-10-30")[0] == pd.Timestamp("2020-10-30 13:30") and us.session_bounds("2020-11-02")[0] == pd.Timestamp("2020-11-02 14:30")      # EDT ended on 1 November
    tg = get_calendar("TARGET").session_bounds("2021-07-01")
    assert tg == (pd.Timestamp("2021-07-01 07:00"), pd.Timestamp("2021-07-01 15:00"))             # 09:00-17:00 Frankfurt in summer (UTC+2)
    o, c = get_calendar("24x7").session_bounds("2021-07-01")
    assert o == pd.Timestamp("2021-07-01 00:00") and c == pd.Timestamp("2021-07-02 00:00")


def test_cross_market_decision_times_are_ordered_by_the_real_session_close():
    """A Tokyo-style 06:00 UTC close precedes the New York close the same calendar day: alignment is by availability instant, not by date label."""
    from src.research.datalayer import align_asof

    ny = get_calendar("US").session_bounds("2020-07-06")[1]
    out = align_asof({"jp": pd.DataFrame({"available_at": ["2020-07-06 06:00"], "value": [1.0]}), "us": pd.DataFrame({"available_at": [ny], "value": [2.0]})}, [pd.Timestamp("2020-07-06 12:00"), ny + pd.Timedelta(minutes=1)])
    assert out["jp"].tolist() == [1.0, 1.0] and np.isnan(out["us"].iloc[0]) and out["us"].iloc[1] == 2.0


# --- what is NOT covered, recorded as executable limitations (KNOWN_LIMITATIONS / row S5.1.09) -------------------------------------------
def test_limitation_early_closes_are_not_modelled():
    o, c = get_calendar("US").session_bounds("2020-11-27")                                         # the day after Thanksgiving: the NYSE closed at 13:00 New York time (18:00 UTC)
    assert c == pd.Timestamp("2020-11-27 21:00")                                                  # the rule calendar still says 16:00: a limitation, stated in the docs


def test_limitation_adhoc_closures_need_extra_holidays():
    plain = get_calendar("US")
    assert plain.is_business_day("2001-09-12")                                                    # the exchanges were closed 11-14 September 2001: not in the rules
    from src.instruments.calendars import TradingCalendar

    fixed = TradingCalendar(name="US", session=plain.session, extra_holidays=frozenset(pd.Timestamp(d).date() for d in ("2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14")))
    assert not fixed.is_business_day("2001-09-12") and fixed.is_business_day("2001-09-17")


def test_integrity_check_uses_the_calendar_to_catch_a_stamp_on_a_closed_day_and_a_missing_session():
    idx = pd.bdate_range("2020-11-16", "2020-11-30").difference(pd.DatetimeIndex(["2020-11-25"]))              # drop an OPEN day (25 Nov); keep 26 Nov (closed)
    r = it.closed_market(idx, "US")
    kinds = {f.get("kind") for f in r["findings"]}
    assert not r["passed"] and "missing_sessions" in kinds and any("closed" in f["problem"] for f in r["findings"])
