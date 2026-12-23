"""Data-quality framework (P24.06.01): named dimensions, counts and examples per check, planted-defect vs clean-control, adversarial frames, agreement with data.health, determinism, no repair, no composite score.
All frames are synthetic (a seeded random walk)."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.data import health as dh
from src.dataplatform import quality as Q

AS_OF = "2024-07-01"


def clean(n=120, seed=3, start="2024-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": rng.integers(1000, 5000, n).astype(float)}, index=idx)


def run(df, **kw):
    kw.setdefault("as_of", AS_OF)
    kw.setdefault("max_age_days", 30)
    return Q.assess(df, "s", **kw)


def planted():
    """name -> (frame, kwargs, the check that must flag it)."""
    out = {}
    d = clean(); d.iloc[10, d.columns.get_loc("close")] = np.nan; d.iloc[10, d.columns.get_loc("open")] = np.nan
    d.iloc[10, d.columns.get_loc("high")] = np.nan; d.iloc[10, d.columns.get_loc("low")] = np.nan
    out["rows_without_price"] = (d, {})
    d = clean(); d = d.drop(d.index[30:34]); out["missing_periods"] = (d, {})
    d = clean(); d.iloc[5, 1] = np.nan; out["missing_values"] = (d, {})
    d = clean(); d["close"] = d["close"].astype(object); d.iloc[7, d.columns.get_loc("close")] = "n/a"; out["non_numeric_values"] = (d, {})
    d = clean(); d.iloc[8, d.columns.get_loc("volume")] = np.inf; out["non_finite_values"] = (d, {})
    d = clean(); d.iloc[9, d.columns.get_loc("close")] = -1.0; out["non_positive_price"] = (d, {})
    d = clean(); d.iloc[11, d.columns.get_loc("high")] = d.iloc[11]["low"] * 0.9; out["high_below_low"] = (d, {})
    d = clean(); d.iloc[12, d.columns.get_loc("volume")] = -5; out["negative_volume"] = (d, {})
    d = clean(); d = pd.concat([d, d.iloc[[20]]]).sort_index(kind="stable"); out["duplicate_timestamps"] = (d, {})
    d = clean(); d = pd.concat([d.iloc[:30], d.iloc[[40]], d.iloc[30:]]); out["unsorted_index"] = (d, {})
    d = clean(); d.iloc[50:58, d.columns.get_loc("close")] = d.iloc[50]["close"]; out["stale_price_runs"] = (d, {})
    out["stale_series"] = (clean(), {"as_of": "2024-12-31", "max_age_days": 5})
    out["future_dated"] = (clean(), {"as_of": "2024-02-01"})
    d = clean(); d["available_at"] = d.index - pd.Timedelta(days=1); out["available_before_observed"] = (d, {})
    d = clean(); d.iloc[13, d.columns.get_loc("close")] = d.iloc[13]["high"] * 1.5; out["close_outside_range"] = (d, {})
    d = clean(); d.iloc[14, d.columns.get_loc("open")] = d.iloc[14]["high"] * 1.5; out["open_outside_range"] = (d, {})
    d = clean(); extra = pd.DataFrame(d.iloc[[3]].to_numpy(), columns=d.columns, index=[pd.Timestamp("2024-01-06")]); out["closed_market_rows"] = (pd.concat([d, extra]).sort_index(), {})
    out["outside_panel_calendar"] = (clean(), {"expected_index": clean().index[::2]})
    d = clean(); d.iloc[15, d.columns.get_loc("volume")] = 0.0; d.iloc[15, d.columns.get_loc("close")] = d.iloc[14]["close"] * 1.05; out["zero_volume_on_price_move"] = (d, {})
    out["rows_after_expiry"] = (clean(), {"expiry": "2024-03-01"})
    d = clean(); d.iloc[60:, d.columns.get_loc("close")] *= 3; out["extreme_move"] = (d, {})
    d = clean(300); d.iloc[150, d.columns.get_loc("close")] *= 1.35; out["robust_outlier"] = (d, {})
    return out


PLANTED = planted()


def test_every_check_is_named_in_one_dimension_and_all_six_dimensions_exist():
    assert set(Q.DIMENSIONS) == {"completeness", "validity", "uniqueness", "timeliness", "consistency", "plausibility"}
    assert {d for d, _ in Q.CHECKS.values()} == set(Q.DIMENSIONS)
    assert set(PLANTED) | {"index_parseable", "timezone_date_shift", "duplicate_rows"} == set(Q.CHECKS)


def test_the_clean_control_flags_nothing_but_not_applicable_checks_are_not_passes():
    rep = run(clean())
    assert not rep.flagged(), rep.flagged()
    na = {c.check for c in rep.checks if not c.applicable}
    assert {"outside_panel_calendar", "rows_after_expiry", "available_before_observed"} <= na
    assert all(c.severity == "not_applicable" and c.detail for c in rep.checks if not c.applicable)
    assert len(rep.checks) == len(Q.CHECKS)


@pytest.mark.parametrize("check", sorted(PLANTED))
def test_each_planted_defect_is_caught_by_its_check_with_counts_and_examples(check):
    df, kw = PLANTED[check]
    rep = run(df, **kw)
    c = next(x for x in rep.checks if x.check == check)
    assert c.applicable and c.n_flagged >= 1 and c.severity == Q.CHECKS[check][1] and c.examples and c.n_checked >= c.n_flagged, c
    assert c.dimension == Q.CHECKS[check][0]
    assert rep.matrix()[c.dimension][check]["n_flagged"] == c.n_flagged


def test_a_defect_does_not_raise_unrelated_checks_in_other_dimensions():
    rep = run(*[PLANTED["negative_volume"][0]])
    assert rep.flagged() == {"negative_volume"}
    rep = run(PLANTED["duplicate_timestamps"][0])
    assert rep.flagged() <= {"duplicate_timestamps", "duplicate_rows"}


def test_exact_counts_on_hand_built_frames():
    d = clean(); d = d.drop(d.index[30:34])
    c = next(x for x in run(d).checks if x.check == "missing_periods")
    assert c.n_flagged == 4 and c.examples[0]["periods"] == 4
    d = clean(); d.iloc[[3, 4, 5], d.columns.get_loc("volume")] = -1
    assert next(x for x in run(d).checks if x.check == "negative_volume").n_flagged == 3
    d = clean(); d = pd.concat([d, d.iloc[[5, 5]]]).sort_index(kind="stable")
    assert next(x for x in run(d).checks if x.check == "duplicate_timestamps").n_flagged == 2
    d = clean(); d.iloc[50:58, d.columns.get_loc("close")] = 100.0                   # 8 identical closes in a row
    s = next(x for x in run(d).checks if x.check == "stale_price_runs")
    assert s.n_flagged == 8 and s.examples[0]["length"] == 8
    assert next(x for x in run(clean(), as_of="2024-12-31", max_age_days=5).checks if x.check == "stale_series").examples[0]["age_days"] > 150


def test_closed_market_and_holiday_calendar_and_crypto():
    d = clean(start="2024-12-20", n=10)                                          # business days, so it holds 2024-12-25 and 2025-01-01 (US holidays)
    assert next(x for x in run(d, as_of="2025-01-10").checks if x.check == "closed_market_rows").n_flagged == 0
    assert next(x for x in run(d, as_of="2025-01-10", calendar="US").checks if x.check == "closed_market_rows").n_flagged == 2
    crypto = clean(n=20).set_axis(pd.date_range("2024-01-01", periods=20, freq="D"))
    assert not next(x for x in run(crypto, asset_class="crypto").checks if x.check == "closed_market_rows").applicable
    assert next(x for x in run(crypto, asset_class="crypto").checks if x.check == "missing_periods").n_flagged == 0


# ------------------------------------------------------------------------------------------------------------- adversarial
def test_timezone_aware_index_is_normalised_and_a_date_shift_is_reported():
    d = clean(n=30)
    d.index = d.index.tz_localize("Australia/Sydney")                                                          # local midnight = previous day in UTC
    rep = run(d, as_of="2024-03-01")
    c = next(x for x in rep.checks if x.check == "timezone_date_shift")
    assert c.n_flagged == 30 and "Australia/Sydney" in c.detail
    naive = next(x for x in run(clean()).checks if x.check == "timezone_date_shift")
    assert naive.n_flagged == 0 and "naive" in naive.detail
    utc = clean(n=30); utc.index = utc.index.tz_localize("UTC")
    assert next(x for x in run(utc).checks if x.check == "timezone_date_shift").n_flagged == 0


def test_unparseable_or_numeric_index_is_reported_and_other_checks_not_applicable():
    d = clean(n=5)
    d.index = ["2024-01-01", "garbage", "2024-01-03", "2024-01-04", "2024-01-05"]
    rep = run(d)
    assert rep.flagged() == {"index_parseable"} and sum(1 for c in rep.checks if not c.applicable) == len(Q.CHECKS) - 1
    d.index = [20240101, 20240102, 20240103, 20240104, 20240105]
    assert run(d).flagged() == {"index_parseable"}                                  # a number is not a timestamp
    d.index = ["2024-01-01", "now", "2024-01-03", "2024-01-04", "2024-01-05"]
    assert run(d).flagged() == {"index_parseable"}


def test_empty_and_tiny_frames_are_reported_not_passed():
    rep = run(clean().iloc[0:0])
    assert rep.flagged() == {"missing_periods"} and rep.rows == 0 and rep.as_dict()["fingerprint"] == "empty"
    one = run(clean().iloc[:1])
    assert not next(x for x in one.checks if x.check == "missing_periods").applicable
    nan_only = clean(); nan_only[:] = np.nan
    assert "rows_without_price" in run(nan_only).flagged()


def test_bad_arguments_are_refused():
    df = clean()
    for kw in (dict(jump=True), dict(jump=-1), dict(jump=float("nan")), dict(stale_run=1), dict(stale_run=True), dict(max_age_days=-1), dict(outlier_z=0), dict(calendar="MARS")):
        with pytest.raises(Q.QualityError):
            run(df, **kw)
    for bad in (20240430, True, "now", "today"):
        with pytest.raises(ValueError):
            run(df, as_of=bad)
    with pytest.raises(ValueError):
        run(df, expiry=20240301)
    with pytest.raises(Q.QualityError):
        Q.assess([1, 2, 3])
    with pytest.raises(Q.QualityError):
        Q.assess_panel({})


# ------------------------------------------------------------------------------------------------------------- reuse / agreement with data.health
HEALTH_TO_QUALITY = {"duplicate_dates": "duplicate_timestamps", "unsorted": "unsorted_index", "non_positive_price": "non_positive_price", "missing_price": "rows_without_price", "high_below_low": "high_below_low",
                     "close_outside_range": "close_outside_range", "negative_volume": "negative_volume", "large_move": "extreme_move", "stale_prices": "stale_price_runs", "stale_series": "stale_series",
                     "observations_after_expiry": "rows_after_expiry", "missing_periods": "missing_periods", "long_gap": "missing_periods"}


@pytest.mark.parametrize("check", sorted(PLANTED))
def test_the_framework_agrees_with_data_health_on_every_planted_defect(check):
    df, kw = PLANTED[check]
    q = run(df, **kw)
    h = dh.check_series(df, "s", as_of=kw.get("as_of", AS_OF), max_age_days=kw.get("max_age_days", 30), expiry=kw.get("expiry"), expected_index=kw.get("expected_index"))
    mapped = {HEALTH_TO_QUALITY[f.check] for f in h if f.check in HEALTH_TO_QUALITY}
    in_scope = set(HEALTH_TO_QUALITY.values())
    if check in in_scope:
        assert check in mapped, f"data.health did not flag {check}: {[f.check for f in h]}"
    assert mapped <= q.flagged(), (mapped, q.flagged())                              # everything health flags, the framework flags too


def test_the_clean_control_is_clean_for_health_too():
    assert not [f for f in dh.check_series(clean(), "s", as_of=AS_OF, max_age_days=30) if f.severity != "info"]


# ------------------------------------------------------------------------------------------------------------- determinism / no repair / no score
def test_deterministic_json_and_the_input_is_never_modified():
    df, kw = PLANTED["duplicate_timestamps"]
    before = df.copy(deep=True)
    a = json.dumps(run(df, **kw).as_dict(), sort_keys=True, default=str)
    b = json.dumps(run(df.copy(), **kw).as_dict(), sort_keys=True, default=str)
    assert a == b
    pd.testing.assert_frame_equal(df, before)
    assert run(df, **kw).fingerprint == dh.fingerprint({"s": df})


def test_no_composite_score_and_the_legacy_score_label_is_carried():
    d = run(clean()).as_dict()
    assert d["composite_score"] is None and "uncalibrated heuristic" in d["score_note"] and d["legacy_quality_score_label"] == "uncalibrated heuristic"
    assert "score" not in {k for k in d if k not in ("composite_score", "score_note", "legacy_quality_score_label")}
    assert set(d["matrix"]) == set(Q.DIMENSIONS) and d["dimension_summary"]["validity"]["worst_severity"] == "ok"
    assert "nothing is deleted" in d["repairs"]
    from src.research import datalayer as dl
    sc = dl.quality_score(clean()[["close"]], "x").as_dict()
    assert sc["label"] == "uncalibrated heuristic" and "has not been calibrated" in sc["definition"]


def test_panel_matrix_and_order():
    a, b = clean(), PLANTED["negative_volume"][0]
    p = Q.assess_panel({"B": b, "A": a}, as_of=AS_OF, max_age_days=30)
    assert list(p["series"]) == ["A", "B"] and p["matrix"]["validity"]["negative_volume"]["series_flagged"] == 1 and p["matrix"]["validity"]["negative_volume"]["n_flagged"] == 1
    assert p["matrix"]["validity"]["non_positive_price"]["worst_severity"] == "ok" and p["composite_score"] is None


@given(seed=st.integers(0, 10_000), n=st.integers(40, 150))
@settings(max_examples=25, deadline=None)
def test_property_a_clean_random_walk_never_raises_an_error_or_warning(seed, n):
    rep = Q.assess(clean(n, seed), "s", as_of="2024-12-31", max_age_days=400)
    assert not [c for c in rep.checks if c.applicable and c.n_flagged and c.severity in ("error", "warning")]


@given(seed=st.integers(0, 10_000), k=st.integers(0, 4))
@settings(max_examples=25, deadline=None)
def test_property_flag_counts_equal_planted_defect_counts(seed, k):
    d = clean(100, seed)
    d.iloc[[5 + 7 * i for i in range(k)], d.columns.get_loc("volume")] = -1.0
    assert next(c for c in Q.assess(d, "s").checks if c.check == "negative_volume").n_flagged == k
