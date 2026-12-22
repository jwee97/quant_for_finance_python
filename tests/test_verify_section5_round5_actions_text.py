"""Section 5 round-5 independent re-verification: corporate-action value validation across every entry point (matrix), the scenario assumption texts against the engine, and contract tightening of the shared time parser.
Strict xfails pin defects/observations found in round 5; never weaken them."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.data import health as h
from src.research import datalayer as dl
from src.research import integrity as it
from src.utils import timeparse as tp

warnings.filterwarnings("ignore")
IDX = pd.bdate_range("2030-01-01", periods=10)
CLOSE = pd.Series(np.linspace(10.0, 11.0, 10), index=IDX)
BAD_SPLIT = [0, -1, float("nan"), float("inf"), True, np.bool_(True), "2", "nan", None, b"2", 1e6 + 1, float("-inf"), 1e300]
GOOD_SPLIT = [2, 2.0, 0.5, np.float64(2), np.int64(2), np.float32(2), 1e-9, 1e6]


def _raises(f) -> bool:
    try:
        f()
    except ValueError:
        return True
    return False


# ------------------------------------------------------------------------------------------------------------------------------ split values (adjust_prices, health, integrity)
@pytest.mark.parametrize("v", BAD_SPLIT, ids=repr)
def test_adjust_prices_refuses_a_bad_split_value_with_a_value_error(v):
    assert _raises(lambda: dl.adjust_prices(CLOSE, pd.DataFrame({"ex_date": [IDX[5]], "kind": ["split"], "value": [v]})))


@pytest.mark.parametrize("v", BAD_SPLIT, ids=repr)
def test_health_check_corporate_actions_refuses_a_bad_split_ratio(v):
    assert _raises(lambda: h.check_corporate_actions(CLOSE, None, pd.DataFrame({"date": [IDX[5]], "ratio": [v]})))


@pytest.mark.parametrize("v", BAD_SPLIT, ids=repr)
def test_integrity_corporate_actions_refuses_a_bad_split_ratio(v):
    assert _raises(lambda: it.corporate_actions(CLOSE, pd.DataFrame({"date": [IDX[5]], "ratio": [v]})))


@pytest.mark.parametrize("v", GOOD_SPLIT, ids=repr)
def test_every_entry_point_accepts_a_valid_split_value(v):
    out = dl.adjust_prices(CLOSE, pd.DataFrame({"ex_date": [IDX[5]], "kind": ["split"], "value": [v]}))
    assert out["factor"].iloc[:5].tolist() == pytest.approx([1.0 / float(v)] * 5) and out["factor"].iloc[5:].tolist() == [1.0] * 5
    h.check_corporate_actions(CLOSE, None, pd.DataFrame({"date": [IDX[5]], "ratio": [v]}))
    it.corporate_actions(CLOSE, pd.DataFrame({"date": [IDX[5]], "ratio": [v]}))


@pytest.mark.parametrize("v", [float("nan"), float("inf"), float("-inf"), True, np.bool_(True), "2", None, b"2", -1.0], ids=repr)
def test_adjust_prices_refuses_a_bad_dividend_value(v):
    assert _raises(lambda: dl.adjust_prices(CLOSE, pd.DataFrame({"ex_date": [IDX[5]], "kind": ["dividend"], "value": [v]})))


def test_adjust_prices_dividend_total_return_identity_is_exact():
    """dividend d at ex-date price p: factor before = p/(p+d); total_return on the ex-date = (p + d)/p_prev - 1 (hand computation, not the code's formula copied)."""
    px = pd.Series([10.0, 10.0, 9.5, 9.5, 9.5], index=pd.bdate_range("2030-01-01", periods=5))
    out = dl.adjust_prices(px, pd.DataFrame({"ex_date": [px.index[2]], "kind": ["dividend"], "value": [0.5]}))
    assert out["factor"].iloc[:2].tolist() == pytest.approx([9.5 / 10.0] * 2)
    assert out["total_return"].iloc[2] == pytest.approx((9.5 + 0.5) / 10.0 - 1.0)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): a DIVIDEND value is bounded only below: adjust_prices accepts 1e6+1 and 1e300 per share (the split ratio is capped at 1e6 in every entry point); a dividend orders of magnitude above the price "
                   "gives factor ~1e-300 and zeroes the history. src/research/datalayer.py:_actions (kind == 'dividend' checks only v < 0)")
def test_adjust_prices_bounds_a_dividend_against_the_price():
    assert _raises(lambda: dl.adjust_prices(CLOSE, pd.DataFrame({"ex_date": [IDX[5]], "kind": ["dividend"], "value": [1e300]})))


def _ledger_with_position():
    from tests.test_ledger_operations import T0, Fill, make_ledger
    _, led = make_ledger()
    led.apply_fill(T0, Fill(T0, "STK", 100.0, 50.0), mid=50.0)
    return led, T0


@pytest.mark.parametrize("v", [float("nan"), float("inf"), float("-inf")], ids=repr)
def test_ledger_split_refuses_a_non_finite_ratio_and_leaves_the_position_unchanged(v):
    led, t0 = _ledger_with_position()
    with pytest.raises(ValueError):
        led.split(t0, "STK", v)
    assert led.positions["STK"].quantity == 100.0


def test_ledger_split_two_for_one_is_exact_and_value_neutral():
    led, t0 = _ledger_with_position()
    eq0 = led.equity()
    led.split(t0, "STK", 2.0)
    assert led.positions["STK"].quantity == 200.0 and led.positions["STK"].avg_price == 25.0 and led.equity() == pytest.approx(eq0)


@pytest.mark.xfail(strict=True, reason="DEFECT (low; the execsim route caps the ratio to 1.5..10 so no HTTP path reaches it): Ledger.split(ts, id, '2') raises a raw TypeError ('<=' between str and int) after float('2') passed the finite check, "
                   "split(..., True) is accepted as a 1:1 split, split(..., b'2') raises TypeError. Same inputs are clean ValueErrors in adjust_prices / health / integrity. src/ledger/ledger.py:285-294")
@pytest.mark.parametrize("v", ["2", True, np.bool_(True), b"2"], ids=repr)
def test_ledger_split_refuses_a_string_or_a_flag_with_a_value_error(v):
    led, t0 = _ledger_with_position()
    with pytest.raises(ValueError):
        led.split(t0, "STK", v)


@pytest.mark.xfail(strict=True, reason="DEFECT (low, inconsistency): Ledger.split has no upper bound (1e300 gives quantity 1e302, avg price 5e-299); every other entry point caps a split ratio at 1e6. src/ledger/ledger.py:292-294")
def test_ledger_split_has_the_same_upper_bound_as_the_other_entry_points():
    led, t0 = _ledger_with_position()
    with pytest.raises(ValueError):
        led.split(t0, "STK", 1e300)


# ------------------------------------------------------------------------------------------------------------------------------ the HTTP routes
def _adjust(kind, v):
    from src.webapp.api import ApiError
    from src.webapp.datalayer_api import DataLayerApi
    dates = [str(x.date()) for x in IDX]
    body = {"dates": dates, "close": [10 + 0.1 * i for i in range(10)], "actions": [{"ex_date": dates[5], "kind": kind, "value": v}]}
    try:
        DataLayerApi().adjust(body)
        return 200
    except ApiError:
        return 400


@pytest.mark.parametrize("kind", ["split", "dividend"])
@pytest.mark.parametrize("v", [float("nan"), float("inf"), True, "2", None, -1], ids=repr)
def test_route_adjust_answers_400_for_a_bad_action_value(kind, v):
    assert _adjust(kind, v) == 400


@pytest.mark.parametrize("v", [0, 1e6 + 1], ids=repr)
def test_route_adjust_answers_400_for_a_bad_split_ratio(v):
    assert _adjust("split", v) == 400


@pytest.mark.parametrize("v", [0, 2, 1e6], ids=repr)
def test_route_adjust_answers_200_for_the_valid_boundary_values(v):
    assert _adjust("split", v) == (400 if v == 0 else 200)


def test_round4_api_fuzz_still_exempts_the_adjust_action_value_although_it_is_now_refused():
    """Recorded (a stale exemption, not a defect): tests/test_verify_section5_round4_api.py KNOWN_ACCEPTED hides ('actions', 0, 'value') of dl/adjust from the garbage fuzz; the route refuses every garbage value now (matrix above), so the exemption can go."""
    import re
    from pathlib import Path
    text = Path(__file__).with_name("test_verify_section5_round4_api.py").read_text(encoding="utf-8")
    assert re.search(r'KNOWN_ACCEPTED = \{\("dl", "adjust", "a"\): \{\("actions", 0, "value"\)\}\}', text)


# ------------------------------------------------------------------------------------------------------------------------------ assumption texts vs the engine
def _returns(n=400, k=3, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(0.0004 + 0.01 * rng.standard_t(5, size=(n, k)), index=pd.bdate_range("2028-01-03", periods=n), columns=list("abc")[:k])


def test_historical_scenarios_are_overlapping_sums_not_compounded_products():
    from src.portfolio.engine import distributional as D
    R = _returns()
    S = D.historical_scenarios(R, 5)
    x = R.to_numpy()
    assert S.shape == (len(R) - 4, 3) and np.allclose(S[0], x[:5].sum(axis=0)) and np.allclose(S[7], x[7:12].sum(axis=0))
    assert not np.allclose(S[0], np.prod(1 + x[:5], axis=0) - 1)                                   # text: 'overlapping horizon-day sums ... (not compounded)'


def test_student_t_copula_location_scale_are_sample_moments_scaled_by_horizon_and_sqrt_horizon():
    from src.portfolio.engine import distributional as D
    R = _returns(500, 2)
    S1, i1 = D.student_t_copula_scenarios(R, 1, 20000, 3)
    S5, i5 = D.student_t_copula_scenarios(R, 5, 20000, 3)
    m, s = R["a"].mean(), R["a"].std(ddof=1)
    assert i1["a"]["mean"] == m and i1["a"]["sd"] == s                                              # location / scale are the sample mean and sd
    assert np.median(S5[:, 0]) == pytest.approx(5 * m, abs=4e-4)                                   # location x horizon
    assert S5[:, 0].std() / S1[:, 0].std() == pytest.approx(np.sqrt(5), rel=0.05)                  # scale x sqrt(horizon)


def test_student_t_copula_dependence_is_a_gaussian_copula_with_the_sample_correlation():
    from src.portfolio.engine import distributional as D
    rng = np.random.default_rng(2)
    z = rng.standard_normal((800, 2))
    z[:, 1] = 0.6 * z[:, 0] + 0.8 * z[:, 1]
    R = pd.DataFrame(0.01 * z, columns=["a", "b"])
    S, _ = D.student_t_copula_scenarios(R, 1, 20000, 0)
    assert np.corrcoef(S, rowvar=False)[0, 1] == pytest.approx(np.corrcoef(R.to_numpy(), rowvar=False)[0, 1], abs=0.03)


@pytest.mark.xfail(strict=True, reason="DEFECT (medium, statistical; the assumption text 'degrees of freedom fitted by maximum likelihood on the standardised values' is literally true but undisclosed as inconsistent): "
                   "student_t_copula_scenarios standardises by the sample sd (unit VARIANCE) and then calls fit_t_scale, a maximum likelihood fit of a UNIT-SCALE t; the t scale is then re-derived as s*sqrt((nu-2)/nu). "
                   "On exact t(3) data the engine reports nu = 8.6 (true 3; full location-scale ML 2.99), t(5) -> ~12, t(8) -> ~19 (full ML 4.9 and 7.7 on this seed): tails thinner than the data (1% quantile -0.0420 vs data -0.0457). src/portfolio/engine/distributional.py:181-187; src/distributional/predictive.py:354")
@pytest.mark.parametrize("nu", [3, 5, 8])
def test_student_t_copula_degrees_of_freedom_are_near_the_full_maximum_likelihood_estimate(nu):
    from scipy import stats
    from src.portfolio.engine import distributional as D
    x = 0.001 + 0.01 * np.random.default_rng(0).standard_t(nu, size=(20000, 2))
    _, info = D.student_t_copula_scenarios(pd.DataFrame(x, columns=["a", "b"]), 1, 4000, 0)
    full = stats.t.fit(x[:, 0])[0]
    assert abs(info["a"]["nu"] / full - 1.0) < 0.25


@pytest.mark.xfail(strict=True, reason="DEFECT (low): student_t_copula_scenarios with ONE asset raises 'the correlation matrix must be a finite symmetric square matrix' (np.corrcoef of one column is a scalar); the engine UI allows one-asset books. src/portfolio/engine/distributional.py:189")
def test_student_t_copula_works_for_one_asset():
    from src.portfolio.engine import distributional as D
    D.student_t_copula_scenarios(_returns(300, 1), 1, 400, 0)


def test_assumption_texts_name_what_the_engine_does():
    """The four texts in webapp/portfolio_engine_integration.distribution_contracts, claim by claim: every sentence below is true of the code (checked above): sample mean/sd as location/scale; ML only for the degrees of freedom; horizon x location and
    sqrt(horizon) x scale; overlapping sums (historical); center='sample' for a generator with no predictive density is called the window's sample means, not forecasts."""
    from pathlib import Path
    src = (Path(__file__).parent.parent / "src" / "webapp" / "portfolio_engine_integration.py").read_text(encoding="utf-8")
    assert "location = horizon x the daily sample mean, scale = sqrt(horizon) x the daily t scale" in src and "overlapping horizon-day sums of the daily simple returns (not compounded)" in src
    assert "this generator has no predictive density, so they are not forecasts" in src
    assert "degrees of freedom fitted by maximum likelihood on the standardised values (per asset)" in src


@pytest.mark.xfail(strict=True, reason="DEFECT (low, truthfulness by omission): the student_t_copula text says the dependence is 'a Gaussian copula with the sample correlation' but scenarios_from_forecasts passes it through nearest_correlation() (a repair) "
                   "and clips u to [1e-6, 1-1e-6]; nu is bounded to [2.1, 200] (nu = max(nu, 2.1)). None is disclosed in the assumptions. src/distributional/portfolio.py:57-62; src/portfolio/engine/distributional.py:185")
def test_the_student_t_assumption_discloses_the_correlation_repair_and_the_degrees_of_freedom_bounds():
    from pathlib import Path
    src = (Path(__file__).parent.parent / "src" / "webapp" / "portfolio_engine_integration.py").read_text(encoding="utf-8")
    assert "nearest" in src.lower() and "2.1" in src


# ------------------------------------------------------------------------------------------------------------------------------ contract tightening of the shared parser (previously valid input -> now refused)
@pytest.mark.parametrize("value", ["2030-02-28", "2030-02-28 13:45:00", "2030-02-28T13:45:00Z", "20300228", "2030-02", "2030", "2030Q1", "Feb 28, 2030", "28/02/2030", " 2030-02-28 ", np.str_("2030-02-28"),
                                   pd.Timestamp("2030-02-28"), np.datetime64("2030-02-28"), pd.Timestamp("2030-02-28", tz="UTC").to_pydatetime(), pd.Timestamp("2030-02-28").date()], ids=repr)
def test_every_ordinary_time_representation_is_still_accepted(value):
    assert tp.parse_time(value).normalize() in (pd.Timestamp("2030-02-28"), pd.Timestamp("2030-02-01"), pd.Timestamp("2030-01-01"))


def test_a_timezone_aware_time_is_converted_to_utc_and_its_date_label_follows_utc():
    """Recorded behaviour change (acceptable contract tightening, documented in timeparse): before, str(pd.Timestamp(x).date()) of 2030-02-28 23:00-05:00 was '2030-02-28'; date_label now answers the UTC date '2030-03-01'."""
    t = pd.Timestamp("2030-02-28 23:00", tz="America/New_York")
    assert tp.parse_time(t) == pd.Timestamp("2030-03-01 04:00") and tp.date_label(t) == "2030-03-01" and str(t.date()) == "2030-02-28"


@pytest.mark.parametrize("value", [None, pd.NaT, "", float("nan")], ids=repr)
def test_a_missing_scalar_time_is_now_refused_where_pandas_made_it_nat(value):
    """Recorded (acceptable tightening): pd.Timestamp(None / NaT / '') was NaT and silently compared False everywhere; parse_time refuses it. Optional times use parse_optional_time (None stays None)."""
    with pytest.raises(ValueError):
        tp.parse_time(value)
    assert tp.parse_optional_time(None) is None


def test_a_numeric_or_boolean_index_is_refused_not_read_as_1970():
    for idx in (pd.RangeIndex(3), pd.Index([20300101, 20300102]), pd.Index([20300101.0, 20300102.0]), pd.Index([True, False])):
        with pytest.raises(ValueError):
            tp.time_index(idx)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): a string / object date column with ONE missing entry (None or NaN) is refused with the wrong reason ('index holds numbers: a number is not a timestamp (pandas would read it as nanoseconds ...)') "
                   "because a float NaN counts as a number; the same column typed datetime64 with NaT passes, and pandas read the missing string entry as NaT before round 4. A previously valid input is refused AND mislabelled. src/utils/timeparse.py:time_index")
@pytest.mark.parametrize("col", [["2030-01-01", None], ["2030-01-01", float("nan")], pd.Series(["2030-01-01", None])], ids=lambda c: type(c).__name__ + repr(list(c))[:30])
def test_time_index_treats_a_missing_entry_in_a_text_column_as_missing_not_as_a_number(col):
    out = tp.time_index(col)
    assert len(out) == 2 and pd.isna(out[1])


def test_time_index_keeps_missing_entries_of_a_datetime_typed_column():
    out = tp.time_index(pd.Series([pd.Timestamp("2030-01-01"), pd.NaT]))
    assert len(out) == 2 and pd.isna(out[1])


def test_time_index_leaves_a_timezone_aware_index_aware_unlike_parse_time():
    """Recorded inconsistency (observation): parse_time converts to naive UTC, time_index returns a tz-aware DatetimeIndex unchanged, so a frame index and a scalar from the same module can still fail to compare (TypeError naive vs aware)."""
    idx = tp.time_index(pd.date_range("2030-01-01", periods=2, tz="UTC"))
    assert idx.tz is not None and tp.parse_time("2030-01-01").tzinfo is None
