"""Independent verification of research.integrity (S5.1.05/.08/.11/.14/.. checks): >= 20 planted defects the implementer did not use, clean controls, a false-positive rate over many clean draws, and boundary (off-by-one) cases with an independent reference."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research import integrity as it
from src.ml.provenance import frame_hash

T = pd.Timestamp


def walk(n=300, seed=0, start="2020-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"close": 100 * np.cumprod(1 + 0.01 * rng.standard_normal(n)), "volume": rng.integers(1000, 5000, n).astype(float)}, index=idx)


# ---------------------------------------------------------------------------------------------------------------- look-ahead builders
def b_center(d):
    return pd.DataFrame({"f": d["close"].rolling(5, center=True).mean()})


def b_gapfill_bfill(d):
    return pd.DataFrame({"f": d["close"].where(d.index.dayofweek != 2).bfill().pct_change()})


def b_fullrank(d):
    return pd.DataFrame({"f": d["close"].pct_change().rank(pct=True)})


def b_shift_neg(d):
    return pd.DataFrame({"f": d["close"].rolling(10).mean().shift(-3)})


def b_minmax(d):
    return pd.DataFrame({"f": (d["close"] - d["close"].min()) / (d["close"].max() - d["close"].min())})


def b_tomorrow_sign(d):
    return pd.DataFrame({"f": (d["close"].shift(-1) > d["close"]).astype(float)})


GAPS = walk().index[[130, 131, 132, 210, 211]]


def b_interp(d):
    x = d["close"].copy()
    x.loc[x.index.intersection(GAPS)] = np.nan
    return pd.DataFrame({"f": x.interpolate()})


def b_vol_future_mean(d):
    return pd.DataFrame({"f": d["volume"] / d["volume"].mean()})


def c_ewm(d):
    return pd.DataFrame({"f": d["close"].ewm(span=10).mean()})


def c_trail_z(d):
    r = d["close"].pct_change()
    return pd.DataFrame({"f": (r - r.rolling(20).mean()) / r.rolling(20).std()})


def c_lagged(d):
    return pd.DataFrame({"f": d["close"].pct_change().shift(1)})


def c_ffill(d):
    x = d["close"].copy()
    x.loc[x.index.intersection(GAPS)] = np.nan
    return pd.DataFrame({"f": x.ffill()})


def c_expanding_minmax(d):
    c = d["close"]
    return pd.DataFrame({"f": (c - c.expanding().min()) / (c.expanding().max() - c.expanding().min() + 1e-12)})


PLANTED_BUILDERS = [b_center, b_gapfill_bfill, b_fullrank, b_shift_neg, b_minmax, b_tomorrow_sign, b_interp, b_vol_future_mean]
CLEAN_BUILDERS = [c_ewm, c_trail_z, c_lagged, c_ffill, c_expanding_minmax]


@pytest.mark.parametrize("builder", PLANTED_BUILDERS, ids=lambda f: f.__name__)
def test_planted_lookahead_is_caught(builder):
    d = walk()
    cuts = [d.index[100], d.index[131], d.index[140], d.index[200], d.index[210], d.index[250]]
    assert not it.truncation_invariance(builder, d, cuts)["passed"]


@pytest.mark.parametrize("builder", CLEAN_BUILDERS, ids=lambda f: f.__name__)
def test_clean_builders_pass(builder):
    d = walk()
    assert it.truncation_invariance(builder, d, [d.index[100], d.index[131], d.index[140], d.index[200], d.index[210], d.index[250]])["passed"]


def test_lookahead_at_a_cut_that_exposes_only_the_last_row_is_caught():
    """A single-row leak (the last row uses the next day) is visible only if the cut sits right before it: the check certifies only the given cuts (stated in scope)."""
    d = walk()

    def leak_one_day(x):
        f = x["close"].pct_change()
        out = f.copy()
        if len(x) > 200:
            out.iloc[150] = x["close"].iloc[151] / x["close"].iloc[150] - 1
        return pd.DataFrame({"f": out})
    assert not it.truncation_invariance(leak_one_day, d, [d.index[150]])["passed"]
    assert "given cuts" in it.truncation_invariance(leak_one_day, d, [d.index[150]])["scope"]


# ---------------------------------------------------------------------------------------------------------------- overlapping labels: independent reference at the boundary
@pytest.mark.parametrize("lag,horizon,embargo", [(1, 5, 0), (1, 5, 3), (0, 1, 0), (2, 10, 2), (1, 20, 0)])
def test_overlapping_labels_boundary_off_by_one(lag, horizon, embargo):
    te0 = 200
    # a training row p has its label end at close of day p + lag + horizon and is usable iff that day <= te0 - embargo (a label ending ON the decision close is public at that close)
    last_ok = te0 - embargo - lag - horizon
    assert it.overlapping_labels(400, lag, horizon, range(0, last_ok + 1), range(te0, te0 + 20), embargo)["passed"]
    res = it.overlapping_labels(400, lag, horizon, range(0, last_ok + 2), range(te0, te0 + 20), embargo)
    assert not res["passed"] and res["findings"][0]["n_rows"] == 1 and res["findings"][0]["first_position"] == last_ok + 1


def test_training_rows_after_the_test_window_are_flagged():
    assert not it.overlapping_labels(400, 1, 5, list(range(0, 100)) + list(range(260, 300)), range(200, 260), 0)["passed"]


# ---------------------------------------------------------------------------------------------------------------- vintages
REC = pd.DataFrame({"reference_date": ["2020-03-31"] * 3, "value": [2.0, 2.6, 2.9], "available_at": ["2020-04-30 12:30", "2020-06-25 12:30", "2020-09-30 12:30"], "vintage": [0, 1, 2]})


def used(value, decision):
    return pd.DataFrame({"reference_date": ["2020-03-31"], "decision_date": [decision], "value": [value]})


def test_vintage_same_day_before_release_hour_is_caught_and_after_is_clean():
    assert not it.vintage_use(used(2.6, "2020-06-25 09:00"), REC)["passed"]       # revised value used 3.5 hours before it was published
    assert it.vintage_use(used(2.6, "2020-06-25 13:00"), REC)["passed"]
    assert it.vintage_use(used(2.0, "2020-06-25 09:00"), REC)["passed"]


def test_vintage_obsolete_value_used_after_revision_is_caught():
    assert not it.vintage_use(used(2.0, "2020-07-15"), REC)["passed"]              # revision to 2.6 already public
    assert it.vintage_use(used(2.6, "2020-07-15"), REC)["passed"]
    assert it.vintage_use(used(2.9, "2020-10-15"), REC)["passed"]


def test_vintage_value_not_yet_released_is_caught():
    assert not it.vintage_use(used(2.0, "2020-04-15"), REC)["passed"]


def test_vintage_tolerance_is_tight():
    assert not it.vintage_use(used(2.6 + 1e-9, "2020-07-15"), REC)["passed"]


# ---------------------------------------------------------------------------------------------------------------- corporate actions
def split_series(ratio, at=150, seed=1):
    d = walk(300, seed)["close"].copy()
    d.loc[d.index >= d.index[at]] = d.loc[d.index >= d.index[at]] / ratio
    return d


def test_adjusted_series_used_as_if_unadjusted_with_recorded_split_is_caught():
    smooth = walk(300, 1)["close"]                                   # no jump at the recorded split date: the series was back-adjusted
    sp = pd.DataFrame({"date": [smooth.index[150]], "ratio": [2.0]})
    assert not it.corporate_actions(smooth, sp)["passed"]


def test_split_recorded_one_day_late_is_caught():
    s = split_series(2.0)
    assert not it.corporate_actions(s, pd.DataFrame({"date": [s.index[151]], "ratio": [2.0]}))["passed"]
    assert it.corporate_actions(s, pd.DataFrame({"date": [s.index[150]], "ratio": [2.0]}))["passed"]


def test_unrecorded_five_to_one_and_reverse_split_are_caught():
    assert not it.corporate_actions(split_series(5.0), None)["passed"]
    assert not it.corporate_actions(split_series(0.5), None)["passed"]
    sp = split_series(0.5)
    assert it.corporate_actions(sp, pd.DataFrame({"date": [sp.index[150]], "ratio": [0.5]}))["passed"]


@pytest.mark.xfail(strict=True, reason="LIMITATION (documented scope 2:1..20:1 integers): an unrecorded 3:2 split (ratio 1.5, a common real ratio) is not detected")
def test_unrecorded_three_for_two_split_is_caught():
    assert not it.corporate_actions(split_series(1.5), None)["passed"]


def test_ordinary_moves_do_not_trigger_the_split_check():
    d = walk(300, 2)["close"].copy()
    d.iloc[100] = d.iloc[99] * 0.92
    d.iloc[101:] *= 0.92
    assert it.corporate_actions(d, None)["passed"]


def test_a_genuine_fifty_percent_crash_is_flagged_as_unexplained_discontinuity_false_positive():
    """Documented ambiguity: a real -50% one-day move is indistinguishable from an unrecorded 2:1 split without an actions table; the check flags it (a stated false positive, not a bug)."""
    d = walk(300, 2)["close"].copy()
    d.iloc[150:] *= 0.5
    assert not it.corporate_actions(d, None)["passed"]


# ---------------------------------------------------------------------------------------------------------------- delisting
def test_delisting_prices_continue_a_week_after_and_boundary():
    d = walk(300, 3)["close"]
    dl = d.index[100]
    assert not it.delisting(d, dl, True)["passed"]
    assert it.delisting(d.loc[:dl + pd.Timedelta(days=1)], dl, True)["passed"]            # a print on the delisting day itself and next calendar day tolerated
    assert not it.delisting(d.loc[:dl + pd.Timedelta(days=3)], dl, True)["passed"]
    assert not it.delisting(d.loc[:dl], dl, False)["passed"]


@pytest.mark.xfail(strict=True, reason="LIMITATION, now documented (module docstring and docs/research_architecture.md): delisting() works from a delisting date the caller supplies and cannot discover one from prices; a series that merely stops passes. Original verifier finding: the module doc used to claim it flags a series that stops without a recorded terminal return treatment")
def test_series_that_stops_silently_is_flagged():
    d = walk(300, 3)["close"]
    end = d.copy()
    end.iloc[200:] = np.nan
    full = pd.DataFrame({"x": end, "y": d})
    assert not it.delisting(full["x"], None, False)["passed"]


# ---------------------------------------------------------------------------------------------------------------- stale vs illiquid
def test_stale_run_boundary_off_by_one():
    s = walk(100, 4)["close"].copy()
    s.iloc[40:44] = s.iloc[40]                    # 4 identical closes
    assert it.stale_prices(s, 5)["passed"]
    s.iloc[40:45] = s.iloc[40]                    # 5 identical closes
    assert not it.stale_prices(s, 5)["passed"]


def test_legitimately_illiquid_flat_price_is_flagged_documented_false_positive():
    """The check sees closes only (no volume): a thinly traded name that legitimately prints the same close is flagged; the finding text is the only distinction available."""
    s = walk(100, 4)["close"].copy()
    s.iloc[40:50] = s.iloc[40]
    assert not it.stale_prices(s, 5)["passed"]


# ---------------------------------------------------------------------------------------------------------------- closed market / calendars
@pytest.mark.parametrize("day", ["2021-04-02", "2023-06-19", "2022-06-20", "2022-12-26", "2021-07-05", "2020-11-26", "2019-04-19", "2024-03-29", "2023-01-02", "2024-11-28"])
def test_observation_on_a_true_nyse_closure_is_caught(day):
    idx = pd.bdate_range(T(day) - pd.Timedelta(days=10), T(day) + pd.Timedelta(days=10))
    assert not it.closed_market(idx, "US")["passed"]


@pytest.mark.parametrize("day", ["2021-12-31", "2021-06-18", "2020-10-12", "2020-11-11", "2022-06-17", "2023-11-24", "2019-07-05"])
def test_open_days_are_not_flagged(day):
    # 2021-12-31 (New Year's Day fell on a Saturday: NYSE stays open), 2021-06-18 (Juneteenth not yet a holiday), Columbus and Veterans Day, the day after Thanksgiving
    from src.instruments.calendars import get_calendar
    assert get_calendar("US").is_business_day(T(day)) is True
    assert it.closed_market(pd.DatetimeIndex([T(day)]), "US")["passed"]


def test_christmas_2021_observed_friday_is_closed():
    from src.instruments.calendars import get_calendar
    assert get_calendar("US").is_business_day(T("2021-12-24")) is False and get_calendar("US").is_business_day(T("2021-12-31")) is True


def test_missing_session_is_caught():
    idx = pd.bdate_range("2022-03-01", "2022-03-31").delete(10)
    r = it.closed_market(idx, "US")
    assert not r["passed"] and any(f.get("kind") == "missing_sessions" for f in r["findings"])


def test_a_clean_calendar_period_with_holidays_correctly_absent_passes():
    from src.instruments.calendars import get_calendar
    cal = get_calendar("US")
    idx = cal.business_days(T("2019-01-01"), T("2024-12-31"))
    assert it.closed_market(idx, "US")["passed"]


# ---------------------------------------------------------------------------------------------------------------- alignment around DST, holidays, publication lag
def test_alignment_dst_shift_close_time_assumed_fixed_is_caught():
    # NY close is 20:00 UTC in summer (EDT) and 21:00 UTC in winter (EST). A pipeline that assumes 21:00 UTC all year joins the summer close one hour too late.
    series = {"spx": pd.DataFrame({"available_at": ["2020-03-06 21:00", "2020-03-09 20:00", "2020-03-10 20:00"], "value": [100.0, 101.0, 102.0]})}      # DST began 8 Mar 2020
    dec = ["2020-03-09 20:30", "2020-03-10 20:30"]
    right = pd.DataFrame({"spx": [101.0, 102.0]}, index=dec)
    assert it.alignment(series, dec, right)["passed"]
    assumed = pd.DataFrame({"spx": [100.0, 101.0]}, index=dec)                      # as if the close were published at 21:00 UTC: one day stale
    assert not it.alignment(series, dec, assumed)["passed"]


def test_alignment_publication_one_second_after_decision_is_caught_and_equal_is_clean():
    series = {"x": pd.DataFrame({"available_at": ["2020-01-02 10:00:00", "2020-01-02 12:00:01"], "value": [1.0, 2.0]})}
    assert not it.alignment(series, ["2020-01-02 12:00:00"], pd.DataFrame({"x": [2.0]}, index=["2020-01-02 12:00:00"]))["passed"]
    assert it.alignment(series, ["2020-01-02 12:00:01"], pd.DataFrame({"x": [2.0]}, index=["2020-01-02 12:00:01"]))["passed"]
    assert it.alignment(series, ["2020-01-02 12:00:00"], pd.DataFrame({"x": [1.0]}, index=["2020-01-02 12:00:00"]))["passed"]


def test_alignment_holiday_carry_forward_is_clean_but_zero_fill_is_caught():
    series = {"jp": pd.DataFrame({"available_at": ["2020-01-03 06:00", "2020-01-08 06:00"], "value": [10.0, 11.0]})}      # Tokyo closed 4-7 Jan
    dec = ["2020-01-06 14:00", "2020-01-07 14:00"]
    assert it.alignment(series, dec, pd.DataFrame({"jp": [10.0, 10.0]}, index=dec))["passed"]
    assert not it.alignment(series, dec, pd.DataFrame({"jp": [0.0, 0.0]}, index=dec))["passed"]
    assert not it.alignment(series, dec, pd.DataFrame({"jp": [np.nan, np.nan]}, index=dec))["passed"]


# ---------------------------------------------------------------------------------------------------------------- mutation, provenance, missing
def test_one_ulp_mutation_and_dtype_change_are_detected_clean_copy_passes():
    f = pd.DataFrame({"a": np.linspace(1, 2, 50)})
    h = frame_hash(f)["sha256"]
    g = f.copy()
    g.iloc[10, 0] = np.nextafter(g.iloc[10, 0], 3.0)
    assert not it.dataset_mutation(g, h)["passed"] and it.dataset_mutation(f.copy(), h)["passed"]
    assert not it.dataset_mutation(f.astype("float32"), h)["passed"]
    assert not it.dataset_mutation(f.rename(columns={"a": "b"}), h)["passed"]


def test_missing_gap_boundary():
    n = 100
    ok = pd.DataFrame({"x": np.where((np.arange(n) >= 10) & (np.arange(n) < 15), np.nan, 1.0)})        # gap of exactly 5
    bad = pd.DataFrame({"x": np.where((np.arange(n) >= 10) & (np.arange(n) < 16), np.nan, 1.0)})       # gap of 6
    assert it.missing_data(ok, 0.5, 5)["passed"] and not it.missing_data(bad, 0.5, 5)["passed"]
    share = pd.DataFrame({"x": np.where(np.arange(n) % 20 == 0, np.nan, 1.0)})                         # 5 % missing: not above the 5 % limit
    assert it.missing_data(share, 0.05, 5)["passed"] and not it.missing_data(share, 0.049, 5)["passed"]


def test_provenance_match_field_missing_and_future_dates():
    from src.research import contracts as C
    f = pd.DataFrame({"a": np.arange(10.0)}, index=pd.bdate_range("2020-01-01", periods=10))
    h = frame_hash(f)["sha256"]
    snap = C.DataSnapshot(snapshot_id="s", as_of="2020-12-31", universe=("a",), fields=("a", "zz"), provenance=C.Provenance(source="platform", content_hash=h, observed_through="2020-01-10", available_through="2020-01-10"))
    r = it.provenance_match(snap, f)
    assert not r["passed"] and any("fields" in x["problem"] for x in r["findings"]) and any("after the declared available_through" in x["problem"] for x in r["findings"])


def test_survivorship_removal_outside_sample_and_unknown_cases():
    from src.research.universe_pit import PitUniverse
    u = PitUniverse("s")
    u.declare_coverage("2000-01-01", "complete")
    for s in "ABCDEF":
        u.record(s, "add", "2010-01-01")
    u.record("F", "delist", "2012-06-01")
    px = walk(300, 5, "2020-01-01")["close"]
    panel = pd.DataFrame({s: px for s in "ABCDE"})
    assert it.survivorship(panel, u)["passed"]                                                    # F left in 2012, before the sample: its absence is correct
    assert not it.survivorship(panel, u, start="2011-01-01", end="2013-01-01")["passed"]
    assert not it.survivorship(panel)["passed"]                                                   # six... five survivors, no universe given: the survivor-only signature
    assert it.survivorship(panel.iloc[:, :4])["passed"]                                           # <5 names: the signature check does not fire (stated threshold)


# ---------------------------------------------------------------------------------------------------------------- false-positive rate on many clean draws
def test_false_positive_rate_on_clean_data():
    fp = {"stale": 0, "closed": 0, "corp": 0, "missing": 0, "trunc": 0, "mutation": 0}
    n = 120
    for seed in range(n):
        d = walk(260, seed, "2021-01-04")
        fp["stale"] += not it.stale_prices(d["close"])["passed"]
        from src.instruments.calendars import get_calendar
        idx = get_calendar("US").business_days(d.index[0], d.index[-1])
        fp["closed"] += not it.closed_market(idx, "US")["passed"]
        fp["corp"] += not it.corporate_actions(d["close"], None)["passed"]
        fp["missing"] += not it.missing_data(d[["close"]])["passed"]
        fp["trunc"] += not it.truncation_invariance(c_trail_z, d, [d.index[100], d.index[180]])["passed"]
        fp["mutation"] += not it.dataset_mutation(d, frame_hash(d)["sha256"])["passed"]
    assert fp == {k: 0 for k in fp}, fp
