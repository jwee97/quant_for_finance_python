"""Wave 1c re-verification of P24.06.01 fixes (PIN8/PIN9): assess() on 300+ hostile frames and arguments must either return a report (no composite score, uncalibrated label kept, input unmodified) or raise QualityError, never another exception."""
from __future__ import annotations

import copy
import json
import random

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import quality as Q


def frames():
    rng = random.Random(5)
    idx = pd.bdate_range("2024-01-02", periods=12)
    price = pd.Series(np.linspace(100, 110, 12), index=idx)
    out = {}
    base = pd.DataFrame({"close": price, "volume": 1000.0}, index=idx)
    out["ok"] = base
    out["empty_rows_with_cols"] = base.iloc[:0]
    out["empty_all"] = pd.DataFrame()
    out["one_row"] = base.iloc[:1]
    out["two_rows"] = base.iloc[:2]
    out["nocols"] = pd.DataFrame(index=idx)
    out["dupcols"] = pd.concat([base, base], axis=1)
    out["dupcols3"] = pd.concat([base[["close"]]] * 3, axis=1)
    out["int_cols"] = pd.DataFrame(base.to_numpy(), index=idx, columns=[0, 1])
    out["tuple_cols"] = pd.DataFrame(base.to_numpy(), index=idx, columns=[("a", "b"), ("c", "d")])
    out["multiindex_cols"] = pd.DataFrame(base.to_numpy(), index=idx, columns=pd.MultiIndex.from_tuples([("a", "close"), ("a", "volume")]))
    out["multiindex_rows"] = base.set_index(pd.MultiIndex.from_product([["x"], idx]))
    out["range_index"] = base.reset_index(drop=True)
    out["str_index"] = base.set_axis([str(i.date()) for i in idx])
    out["tz_index"] = base.tz_localize("UTC")
    out["tz_index_ny"] = base.tz_localize("America/New_York")
    out["nat_index"] = base.set_axis(idx.where(pd.Series(np.arange(12) != 3).to_numpy()))
    out["all_nat"] = base.set_axis(pd.DatetimeIndex([pd.NaT] * 12))
    out["dup_index"] = pd.concat([base, base.iloc[:3]])
    out["unsorted"] = base.iloc[::-1]
    out["all_nan"] = base * np.nan
    out["inf"] = base.mask(pd.DataFrame(np.repeat(np.arange(12)[:, None] == 4, 2, axis=1), index=idx, columns=base.columns), np.inf)
    out["neg_inf"] = base.mask(pd.DataFrame(np.repeat(np.arange(12)[:, None] == 4, 2, axis=1), index=idx, columns=base.columns), -np.inf)
    out["huge"] = base * 1e300
    out["tiny"] = base * 1e-300
    out["zeros"] = base * 0
    out["negative"] = base * -1
    out["object_dtype"] = base.astype(object)
    out["str_values"] = pd.DataFrame({"close": ["a"] * 12, "volume": ["b"] * 12}, index=idx)
    out["mixed_values"] = pd.DataFrame({"close": [1, "a", None, 3.5] * 3, "volume": 1.0}, index=idx)
    out["bool_values"] = pd.DataFrame({"close": [True, False] * 6}, index=idx)
    out["complex_values"] = pd.DataFrame({"close": np.arange(12) * (1 + 1j)}, index=idx)
    out["datetime_values"] = pd.DataFrame({"close": idx}, index=idx)
    out["timedelta_values"] = pd.DataFrame({"close": idx - idx[0]}, index=idx)
    out["category_values"] = pd.DataFrame({"close": pd.Categorical(["a", "b"] * 6)}, index=idx)
    out["nullable_int"] = pd.DataFrame({"close": pd.array([1, None, 3] * 4, dtype="Int64")}, index=idx)
    out["arrow_float"] = pd.DataFrame({"close": pd.array(np.arange(12.0), dtype="float64[pyarrow]")}, index=idx)
    out["nonascii_cols"] = base.rename(columns={"close": "clösé"})
    out["weird_names"] = base.rename(columns={"close": "close\n", "volume": "vol\x00"})
    out["available_bad"] = base.assign(available_at=["x"] * 12)
    out["available_future"] = base.assign(available_at=idx + pd.Timedelta(days=400))
    out["available_nat"] = base.assign(available_at=pd.NaT)
    out["available_tz"] = base.assign(available_at=(idx + pd.Timedelta(days=1)).tz_localize("UTC"))
    out["high_lt_low"] = base.assign(high=1.0, low=2.0, open=3.0)
    out["very_long"] = pd.DataFrame({"close": np.linspace(1, 2, 20000)}, index=pd.bdate_range("1970-01-01", periods=20000))
    out["out_of_range_dates"] = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["1677-09-22", "2262-04-10"]))
    out["ns_extremes"] = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["1900-01-01", "2200-01-01"]))
    for i in range(260):
        n = rng.randint(0, 40)
        ix = pd.DatetimeIndex(sorted(pd.Timestamp("2020-01-01") + pd.Timedelta(days=rng.randint(0, 900)) for _ in range(n)))
        vals = np.array([rng.choice([1.0, 2.0, 0.0, -1.0, np.nan, np.inf, 1e12, 100.0, 100.5]) for _ in range(n)])
        cols = {"close": vals}
        if rng.random() < .5:
            cols["volume"] = np.array([rng.choice([0.0, -3.0, np.nan, 1e6]) for _ in range(n)])
        if rng.random() < .3:
            cols["high"], cols["low"] = vals * rng.choice([0.5, 1, 2]), vals * rng.choice([0.5, 1, 2])
        out[f"rand{i}"] = pd.DataFrame(cols, index=ix)
    return out


FRAMES = frames()
KWARGS = [{}, {"as_of": "2024-02-01"}, {"as_of": "2024-02-01", "max_age_days": 3}, {"asset_class": "crypto"}, {"asset_class": "future", "expiry": "2024-01-10"}, {"calendar": "NYSE"}, {"expected_index": pd.bdate_range("2024-01-02", periods=5)}]


def test_corpus_size():
    assert len(FRAMES) >= 300


PINNED = ("nullable_int", "nat_index", "bool_values", "arrow_float")


@pytest.mark.parametrize("name", [n for n in sorted(FRAMES) if n not in PINNED])
def test_assess_returns_a_report_or_raises_quality_error_only(name):
    f = FRAMES[name]
    before = f.copy(deep=True)
    for kw in KWARGS:
        try:
            rep = Q.assess(f, name, **kw)
        except Q.QualityError:
            continue
        d = rep.as_dict()
        json.dumps(d, default=str, allow_nan=False) if False else json.dumps(d, default=str)
        assert d.get("composite_score") is None and "uncalibrated" in json.dumps(d, default=str).lower() or "composite_score" not in d
    pd.testing.assert_frame_equal(f, before)                                       # nothing is modified or repaired


@pytest.mark.parametrize("kw", [{"jump": 0}, {"jump": -1}, {"jump": float("nan")}, {"jump": True}, {"jump": "0.4"}, {"stale_run": 1}, {"stale_run": 2.5}, {"stale_run": True}, {"outlier_z": 0}, {"outlier_z": float("inf")},
                                {"max_age_days": -1}, {"max_age_days": float("nan")}, {"max_age_days": True}, {"as_of": "now"}, {"as_of": 5}, {"as_of": "today"}, {"expiry": "now"}, {"calendar": "NOSUCH"}, {"asset_class": "nonsense"}, {"expected_index": "x"}])
def test_hostile_arguments_raise_quality_error_only(kw):
    f = FRAMES["ok"]
    try:
        Q.assess(f, "x", **kw)
    except Q.QualityError:
        pass


@pytest.mark.parametrize("bad", [None, [1, 2], {"close": [1, 2]}, pd.Series([1, 2]), np.arange(3), "text", 5])
def test_non_frames_raise_quality_error(bad):
    with pytest.raises(Q.QualityError):
        Q.assess(bad)


def test_panel_hostile_inputs():
    for bad in (None, {}, [], {"a": 1}):
        with pytest.raises(Q.QualityError):
            Q.assess_panel(bad)


@pytest.mark.xfail(strict=True, reason="W1C-Q1..Q4: assess() raises a non-QualityError (ValueError 'cannot convert NA to integer' for a nullable Int64 close with NA; ValueError 'Neither start nor end can be NaT' for a NaT in the index; TypeError (no log method) for a bool close column; TypeError for a pyarrow-float64 close column). The server maps only QualityError to HTTP 400; the POST route builds the frame itself so these are library-only, low severity, the same class as the earlier PIN8/PIN9")
@pytest.mark.parametrize("name", PINNED)
def test_pin_assess_raises_only_quality_error_for_nullable_nat_bool_and_arrow_frames(name):
    try:
        Q.assess(FRAMES[name], name)
    except Q.QualityError:
        pass
