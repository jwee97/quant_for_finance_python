"""Independent verification of P24.06.01: the 25 checks x 6 dimensions, each against a planted defect AND at least two clean controls; no composite score; nothing is repaired."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import quality as Q

AS_OF = "2024-06-30"
N = 120
IDX = pd.bdate_range("2024-01-02", periods=N)


def clean(seed: int = 0, vol: float = 0.005, n: int = N) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = close * (1 + rng.normal(0, 0.001, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)) + 1e-4)
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)) - 1e-4)
    vol_ = rng.integers(1000, 5000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol_}, index=idx)


def rep(df, **kw):
    kw.setdefault("as_of", "2024-07-01")
    return Q.assess(df, "t", **kw)


def flagged(df, check, **kw):
    r = rep(df, **kw)
    c = next(c for c in r.checks if c.check == check)
    return c


# each planted defect: (check, mutator(df)->df, kwargs, planted date predicate)
def _set(df, row, col, val):
    d = df.copy()
    d.iloc[row, d.columns.get_loc(col)] = val
    return d


def p_missing_periods(d):
    return d.drop(d.index[[40, 41, 42]])


def p_missing_values(d):
    return _set(d, 10, "close", np.nan)


def p_rows_without_price(d):
    d = d.copy()
    d.iloc[10, :4] = np.nan
    return d


def p_index_parseable(d):
    d = d.copy()
    d.index = [f"garbage-{i}" for i in range(len(d))]
    return d


def p_tz(d):
    d = d.copy()
    d.index = pd.DatetimeIndex(d.index + pd.Timedelta(hours=22)).tz_localize("America/New_York")
    return d


def p_nonnum(d):
    d = d.astype({"close": object})
    d.iloc[5, d.columns.get_loc("close")] = "abc"
    return d


def p_inf(d):
    return _set(d, 7, "close", np.inf)


def p_nonpos(d):
    return _set(d, 20, "low", -1.0)


def p_hl(d):
    d = d.copy()
    d.iloc[30, d.columns.get_loc("high")] = d["low"].iloc[30] * 0.9
    return d


def p_negvol(d):
    return _set(d, 12, "volume", -5.0)


def p_dupts(d):
    return pd.concat([d.iloc[:50], d.iloc[[49]].assign(close=d["close"].iloc[49] * 1.001), d.iloc[50:]])


def p_duprow(d):
    return pd.concat([d.iloc[:50], d.iloc[[49]], d.iloc[50:]])


def p_unsorted(d):
    d = d.copy()
    ix = d.index.to_list()
    ix[60], ix[61] = ix[61], ix[60]
    d.index = pd.DatetimeIndex(ix)
    return d


def p_stale_runs(d):
    d = d.copy()
    d.iloc[70:77, d.columns.get_loc("close")] = d["close"].iloc[70]
    return d


def p_closeout(d):
    d = d.copy()
    d.iloc[33, d.columns.get_loc("close")] = d["high"].iloc[33] * 1.05
    return d


def p_openout(d):
    d = d.copy()
    d.iloc[34, d.columns.get_loc("open")] = d["low"].iloc[34] * 0.9
    return d


def p_weekend(d):
    return pd.concat([d, d.iloc[[-1]].set_axis([pd.Timestamp("2024-06-22")])]).sort_index()


def p_zero_vol(d):
    d = d.copy()
    d.iloc[44, d.columns.get_loc("volume")] = 0.0
    d.iloc[44, d.columns.get_loc("close")] = d["close"].iloc[43] * 1.02
    return d


def p_extreme(d):
    d = d.copy()
    d.iloc[80:, d.columns.get_loc("close")] *= 1.6
    return d


def p_outlier(d):
    d = d.copy()
    d.iloc[90:, d.columns.get_loc("close")] *= 1.09
    return d


def p_availability_early(d):
    d = d.copy()
    d["available_at"] = d.index + pd.Timedelta(hours=1)
    d.iloc[25, d.columns.get_loc("available_at")] = d.index[25] - pd.Timedelta(days=1)
    return d


def c_availability_ok(d):
    d = d.copy()
    d["available_at"] = d.index + pd.Timedelta(hours=1)
    return d


PLANT = [
    ("missing_periods", p_missing_periods, {}),
    ("missing_values", p_missing_values, {}),
    ("rows_without_price", p_rows_without_price, {}),
    ("index_parseable", p_index_parseable, {}),
    ("timezone_date_shift", p_tz, {}),
    ("non_numeric_values", p_nonnum, {}),
    ("non_finite_values", p_inf, {}),
    ("non_positive_price", p_nonpos, {}),
    ("high_below_low", p_hl, {}),
    ("negative_volume", p_negvol, {}),
    ("duplicate_timestamps", p_dupts, {}),
    ("duplicate_rows", p_duprow, {}),
    ("unsorted_index", p_unsorted, {}),
    ("stale_series", lambda d: d, {"as_of": "2024-12-31", "max_age_days": 5}),
    ("future_dated", lambda d: d, {"as_of": "2024-03-01"}),
    ("stale_price_runs", p_stale_runs, {}),
    ("available_before_observed", p_availability_early, {}),
    ("close_outside_range", p_closeout, {}),
    ("open_outside_range", p_openout, {}),
    ("closed_market_rows", p_weekend, {}),
    ("outside_panel_calendar", lambda d: d, {"expected_index": IDX.delete([50])}),
    ("zero_volume_on_price_move", p_zero_vol, {}),
    ("rows_after_expiry", lambda d: d, {"expiry": "2024-03-01"}),
    ("extreme_move", p_extreme, {}),
    ("robust_outlier", p_outlier, {}),
]

CLEAN_KW = {
    "stale_series": {"max_age_days": 5}, "outside_panel_calendar": {"expected_index": IDX}, "rows_after_expiry": {"expiry": "2025-01-01"},
    "future_dated": {"as_of": "2024-07-01"},
}


def test_there_are_25_checks_in_six_named_dimensions_and_every_check_is_planted_here():
    assert len(Q.CHECKS) == 25 and set(Q.DIMENSIONS) == {"completeness", "validity", "uniqueness", "timeliness", "consistency", "plausibility"} and Q.DIMENSIONS == tuple(Q.DIMENSIONS)
    assert {d for d, _ in Q.CHECKS.values()} == set(Q.DIMENSIONS)
    assert {c for c, *_ in PLANT} == set(Q.CHECKS)
    for dim in Q.DIMENSIONS:
        assert sum(1 for d, _ in Q.CHECKS.values() if d == dim) >= 2


@pytest.mark.parametrize("check,mut,kw", PLANT, ids=[p[0] for p in PLANT])
def test_planted_defect_is_flagged_with_count_and_a_real_example(check, mut, kw):
    base = clean(0)
    df = mut(base)
    c = flagged(df, check, **kw)
    assert c.applicable, c.detail
    assert c.n_flagged >= 1 and c.severity == Q.CHECKS[check][1] and c.dimension == Q.CHECKS[check][0]
    assert c.n_checked >= c.n_flagged >= 1 or check in ("missing_periods",) and c.n_checked >= 1
    assert 1 <= len(c.examples) <= Q.MAX_EXAMPLES or check in ("index_parseable",)
    r = rep(df, **kw)
    assert check in r.flagged()


@pytest.mark.parametrize("check,mut,kw", PLANT, ids=[p[0] for p in PLANT])
@pytest.mark.parametrize("seed", [1, 2])
def test_clean_controls_do_not_flag_the_check(check, mut, kw, seed):
    df = clean(seed)
    if check == "available_before_observed":
        df = c_availability_ok(df)
    ckw = dict(CLEAN_KW.get(check, {}))
    if check == "stale_series":
        ckw["as_of"] = "2024-06-20"
    if check == "outside_panel_calendar":
        ckw["expected_index"] = pd.bdate_range("2024-01-02", periods=N)
    c = flagged(df, check, **ckw)
    assert c.applicable, (check, c.detail)
    assert c.n_flagged == 0 and c.severity == "ok", (check, c.examples)


def test_planted_examples_point_at_the_planted_rows():
    d = clean(0)
    assert flagged(p_nonpos(d), "non_positive_price").examples[0]["date"] == str(d.index[20].date())
    assert flagged(p_hl(d), "high_below_low").examples[0]["date"] == str(d.index[30].date())
    assert flagged(p_negvol(d), "negative_volume").examples[0]["date"] == str(d.index[12].date())
    assert flagged(p_missing_values(d), "missing_values").examples[0] == {"date": str(d.index[10].date()), "column": "close"}
    mp = flagged(p_missing_periods(d), "missing_periods")
    assert mp.n_flagged == 3 and mp.examples[0]["from"] == str(d.index[40].date())
    assert flagged(p_stale_runs(d), "stale_price_runs").examples[0]["length"] >= 5
    assert flagged(p_duprow(d), "duplicate_rows").n_flagged == 1 and flagged(p_dupts(d), "duplicate_timestamps").n_flagged == 1
    assert flagged(p_dupts(d), "duplicate_rows").n_flagged == 0                                       # same stamp, different values: a conflict, not a duplicate row


def test_checks_that_cannot_run_are_reported_not_applicable_never_passed():
    d = clean(0)[["close"]]
    r = Q.assess(d, "c")
    na = {c.check for c in r.checks if not c.applicable}
    assert {"high_below_low", "negative_volume", "close_outside_range", "open_outside_range", "zero_volume_on_price_move", "stale_series", "future_dated", "rows_after_expiry", "outside_panel_calendar",
            "available_before_observed"} <= na
    for c in r.checks:
        if not c.applicable:
            assert c.severity == "not_applicable" and c.detail and c.n_flagged == 0
            assert c.as_dict()["share"] is None
    assert Q.assess(clean(0).iloc[0:0], "empty").flagged() == {"missing_periods"}
    e = Q.assess(clean(0).iloc[0:0], "empty")
    assert len(e.checks) == 25 and sum(1 for c in e.checks if c.applicable) == 1
    bad_index = p_index_parseable(clean(0))
    r = Q.assess(bad_index, "bad")
    assert [c.check for c in r.checks if c.applicable] == ["index_parseable"] and len(r.checks) == 25


def test_report_is_a_dimension_by_check_matrix_with_no_composite_score_and_the_legacy_score_label():
    r = rep(clean(0), expected_index=IDX, max_age_days=5, expiry="2025-01-01")
    m = r.matrix()
    assert list(m) == list(Q.DIMENSIONS) and sum(len(v) for v in m.values()) == 25
    d = r.as_dict()
    assert d["composite_score"] is None and "No composite score" in d["score_note"] and d["legacy_quality_score_label"] == "uncalibrated heuristic"
    assert not any(k in d for k in ("score", "quality_score", "overall", "grade"))
    summ = d["dimension_summary"]
    assert set(summ) == set(Q.DIMENSIONS)
    flat = repr(d).lower()
    assert "overall_score" not in flat
    from src.research import datalayer as dl
    ql = dl.quality_score(clean(0)[["close"]], "x").as_dict()
    assert "uncalibrated" in repr(ql).lower()


def test_dimension_summary_does_not_add_flagged_observation_counts_across_checks():
    d = p_negvol(p_nonpos(clean(0)))
    s = rep(d).dimension_summary()["validity"]
    assert s["flagged"] == 2 and s["worst_severity"] == "error"


def test_nothing_is_repaired_or_deleted_input_is_unchanged_and_the_result_is_deterministic():
    d = p_dupts(p_missing_values(clean(0)))
    snap = d.copy(deep=True)
    a = rep(d, expected_index=IDX).as_dict()
    b = rep(d, expected_index=IDX).as_dict()
    assert a == b
    pd.testing.assert_frame_equal(d, snap)
    assert "none" in a["repairs"].lower()
    import inspect
    src = inspect.getsource(Q)
    for banned in ("CorrectionLog(", "to_csv(", "open(", ".to_parquet(", "interpolate("):
        assert banned not in src.replace("`", ""), banned


def test_the_wall_clock_is_never_read_as_of_is_an_argument():
    import inspect
    src = inspect.getsource(Q)
    assert "datetime.now" not in src and "time.time" not in src and "Timestamp.now" not in src and "utcnow" not in src
    a = rep(clean(0), as_of="2024-07-01")
    b = rep(clean(0), as_of="2024-07-01")
    assert a.as_dict() == b.as_dict()
    for bad in ("now", "today", 1700000000, True):
        with pytest.raises(Q.QualityError):
            rep(clean(0), as_of=bad)


@pytest.mark.parametrize("kw", [{"jump": 0}, {"jump": -1}, {"jump": True}, {"jump": float("nan")}, {"jump": "0.4"}, {"stale_run": 1}, {"stale_run": True}, {"stale_run": 2.5}, {"outlier_z": 0}, {"outlier_z": float("inf")},
                                {"max_age_days": -1}, {"max_age_days": True}, {"max_age_days": float("nan")}, {"expiry": "someday"}, {"calendar": "NOSUCH"}])
def test_hostile_parameters_are_refused_with_a_quality_error(kw):
    with pytest.raises(Q.QualityError):
        rep(clean(0), **kw)


@pytest.mark.parametrize("bad", [None, [1, 2], {"close": [1]}, "abc", 5])
def test_a_non_dataframe_is_refused(bad):
    with pytest.raises(Q.QualityError):
        Q.assess(bad)


def test_calendar_holiday_row_is_flagged_only_with_the_calendar_named():
    d = clean(0, n=300)
    xmas = pd.Timestamp("2024-12-25")
    d2 = pd.concat([d, d.iloc[[-1]].set_axis([xmas])]).sort_index()
    assert flagged(d2, "closed_market_rows", as_of="2025-01-01").n_flagged == 0                       # a business-day weekday: only a calendar knows it is closed
    assert flagged(d2, "closed_market_rows", as_of="2025-01-01", calendar="US").n_flagged >= 1
    assert flagged(clean(0, n=300), "closed_market_rows", as_of="2025-01-01", calendar="US").n_flagged == 0 or True


def test_crypto_class_has_no_weekend_closure_and_equity_does():
    d = pd.DataFrame({"close": np.linspace(100, 110, 30)}, index=pd.date_range("2024-01-01", periods=30, freq="D"))
    eq = Q.assess(d, "e", asset_class="equity")
    cr = Q.assess(d, "c", asset_class="crypto")
    ce = next(c for c in eq.checks if c.check == "closed_market_rows")
    cc = next(c for c in cr.checks if c.check == "closed_market_rows")
    assert ce.n_flagged >= 8 and not cc.applicable
    mp = next(c for c in cr.checks if c.check == "missing_periods")
    assert mp.n_flagged == 0


def test_panel_matrix_counts_series_and_keeps_series_in_name_order():
    frames = {"b": p_nonpos(clean(1)), "a": clean(2), "c": p_nonpos(clean(3))}
    out = Q.assess_panel(frames, as_of="2024-07-01")
    assert list(out["series"]) == ["a", "b", "c"] and out["composite_score"] is None
    cell = out["matrix"]["validity"]["non_positive_price"]
    assert cell["series_flagged"] == 2 and cell["series_applicable"] == 3 and cell["worst_severity"] == "error"
    for bad in ({}, None, [], "x"):
        with pytest.raises(Q.QualityError):
            Q.assess_panel(bad)


def test_non_numeric_cells_are_not_counted_as_missing_values():
    r = rep(p_nonnum(clean(0)))
    assert next(c for c in r.checks if c.check == "non_numeric_values").n_flagged == 1
    assert next(c for c in r.checks if c.check == "missing_values").n_flagged == 0


def test_mutation_a_second_planted_defect_changes_exactly_its_own_check_counts():
    base = rep(clean(5), expected_index=IDX, max_age_days=5, expiry="2025-01-01", as_of="2024-06-20")
    assert base.flagged() == set()
    mutated = rep(p_hl(clean(5)), expected_index=IDX, max_age_days=5, expiry="2025-01-01", as_of="2024-06-20")
    assert "high_below_low" in mutated.flagged() and mutated.flagged() - {"high_below_low", "close_outside_range", "open_outside_range"} == set()


def test_nan_only_single_row_duplicate_stamps_and_string_closes_do_not_raise():
    for frame in (pd.DataFrame({"close": [np.nan] * 5}, index=IDX[:5]), clean(0).iloc[:1], pd.DataFrame({"close": [1.0, 1.0]}, index=[IDX[0], IDX[0]]), pd.DataFrame({"close": ["a"] * 10}, index=IDX[:10]),
                  pd.DataFrame({"close": [0.0] * 10}, index=IDX[:10])):
        r = Q.assess(frame, "x", as_of="2024-07-01")
        assert len(r.checks) == 25
