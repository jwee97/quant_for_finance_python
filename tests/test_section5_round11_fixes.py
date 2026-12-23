"""Round-11 fixes: counts that read the future (lag, embargo, skip, horizon), missing times at the entries the sweep did not probe, the ordering of record fields, the padded-index look-ahead, and a differential
check that every legitimate value of those parameters still gives the result it gave before."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.numeric import checked_counts
from src.utils.timefields import time_fields


# ---------------------------------------------------------------------------------------------------------------------------------- the decorator
@checked_counts(non_negative=("lag",), positive=("h",), finite=("shift",), whole=("lag",))
def _f(x, lag=1, h=1, shift=0.0):
    return x, lag, h, shift


@pytest.mark.parametrize("kw", [{"lag": -1}, {"lag": float("nan")}, {"lag": float("inf")}, {"lag": True}, {"lag": 1.5}, {"lag": "1"}, {"h": 0}, {"h": -2}, {"shift": float("nan")}, {"shift": True}])
def test_checked_counts_refuses_a_negative_nan_infinite_flag_or_fractional_count(kw):
    with pytest.raises(ValueError):
        _f(1, **kw)


def test_checked_counts_passes_legitimate_values_and_negative_finite_ones_unchanged():
    assert _f(1, 0, 1, -0.5) == (1, 0, 1, -0.5)
    assert _f(1, lag=np.int64(3), h=2.0) == (1, 3, 2.0, 0.0)
    assert _f(7) == (7, 1, 1, 0.0)
    assert _f(1, lag=None) == (1, None, 1, 0.0)                                    # an optional count left out is not judged


def test_checked_counts_names_the_function_and_the_argument():
    with pytest.raises(ValueError, match=r"_f\(lag\)"):
        _f(1, lag=-3)


# ---------------------------------------------------------------------------------------------------------------------------------- ordering of record fields
def test_time_fields_order_refuses_fields_that_go_backwards_and_accepts_equal_and_missing():
    from dataclasses import dataclass

    @time_fields(instants=("a", "b"), optional=("c",), order=("a", "b", "c"))
    @dataclass
    class R:
        a: object
        b: object
        c: object = None

    R("2030-01-01", "2030-01-01")
    R("2030-01-01", "2030-02-01", "2030-03-01")
    with pytest.raises(ValueError, match="time order"):
        R("2030-02-01", "2030-01-01")
    with pytest.raises(ValueError, match="time order"):
        R("2030-01-01", "2030-03-01", "2030-02-01")


def test_time_fields_history_not_after_refuses_a_series_that_reaches_past_its_date():
    from dataclasses import dataclass

    @time_fields(instants=("date",), history_not_after=(("history", "date"),))
    @dataclass
    class C:
        date: object
        history: object

    idx = pd.date_range("2030-01-01", periods=5)
    C("2030-01-05", pd.Series(range(5), index=idx))
    C("2030-01-05", pd.Series(dtype=float))
    with pytest.raises(ValueError, match="future"):
        C("2030-01-03", pd.Series(range(5), index=idx))


# ---------------------------------------------------------------------------------------------------------------------------------- legitimate values still work (differential)
def test_legitimate_counts_give_the_results_they_gave_before():
    from src.alphalab.ic import known_at
    from src.ml.intervals import eligible_for_fit
    from src.ml.targets import forward_return
    from src.signals.alpha_engine import forward_returns

    ok = eligible_for_fit(np.arange(30), 1, 3, 20, embargo=0)
    assert int(ok.sum()) == 17 and ok[:17].all()
    assert int(eligible_for_fit(np.arange(30), 1, 3, 20, embargo=2).sum()) == 15
    s = pd.Series(np.arange(10.0))
    assert known_at(s, 3).iloc[3] == 0.0 and known_at(s, 0).equals(s)
    px = pd.DataFrame({"A": np.arange(100, 140.0)}, index=pd.bdate_range("2030-01-02", periods=40))
    fr = forward_return(px, 5, 1)
    assert fr["A"].iloc[0] == px["A"].iloc[6] / px["A"].iloc[1] - 1.0
    rets = pd.DataFrame(np.full((10, 2), 0.01), columns=["a", "b"])
    assert forward_returns(rets, 2)["a"].iloc[0] == pytest.approx(1.01 ** 2 - 1.0)


def test_text_filing_dates_are_ordered_as_instants_and_ISO_text_is_unchanged():
    from src.fundamentals import quarters
    cum = {"Q1": {"value": 100, "period_end": "2023-03-31", "filing_date": "2023-05-05"}, "H1": {"value": 250, "period_end": "2023-06-30", "filing_date": "2023-08-04"},
           "Q3YTD": {"value": 390, "period_end": "2023-09-30", "filing_date": "2023-11-03"}, "FY": {"value": 600, "period_end": "2023-12-31", "filing_date": "2024-02-20"}}
    q = quarters.decumulate(cum)
    assert q["Q3"]["available_from"] == "2023-11-03" and q["Q4"]["available_from"] == "2024-02-20"


def test_the_token_clock_accepts_an_aware_datetime_unchanged():
    import datetime as dt
    from src.webapp.authz import _utc_text
    assert _utc_text(dt.datetime(2030, 1, 1, 12, 0, tzinfo=dt.timezone.utc)) == "2030-01-01T12:00:00Z"
    assert _utc_text(dt.datetime(2030, 1, 1, 21, 0, tzinfo=dt.timezone(dt.timedelta(hours=9)))) == "2030-01-01T12:00:00Z"
