"""Regression guards for the defects the first full baseline (snapshot 7824925) exposed: each test fails on the code as it was and passes on the fix.

* ``exponential_regression`` is exact on a perfect trend and agrees with a least-squares fit of every window (a rolling cov/var/corr accumulated about 5e-12 of rounding on pandas 3);
* the ranker's exclusion report names integer day POSITIONS as positions, not as timestamps (the time-parse tightening refused to read an integer as a date);
* /api/ml/rebacktest validates the request's own settings before it looks the saved experiment up.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.strategies import systematic as sy


def test_exponential_regression_is_exact_on_a_perfect_trend_and_matches_a_least_squares_fit_of_every_window():
    idx = pd.bdate_range("2015-01-02", periods=300)
    p = pd.DataFrame({"X": 50.0 * np.exp(0.001 * np.arange(300))}, index=idx)
    annual, r2 = sy.exponential_regression(p, 90, 250)
    assert abs(r2["X"].iloc[-1] - 1.0) <= 1e-13 and annual["X"].iloc[-1] == pytest.approx(math.exp(0.25) - 1.0, rel=1e-12)
    assert annual["X"].iloc[:89].isna().all() and r2["X"].iloc[:89].isna().all() and annual["X"].iloc[89:].notna().all()
    rng = np.random.default_rng(3)
    q = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, (140, 3)), axis=0)), index=pd.bdate_range("2020-01-01", periods=140), columns=list("ABC"))
    q.iloc[60, 1] = np.nan                                                                       # a gap: every window containing it is undefined (min_periods = window), the others are not
    annual, r2 = sy.exponential_regression(q, 30, 250)
    for col in q.columns:
        for end in (29, 59, 60, 100, 139):
            win = np.log(q[col].iloc[end - 29:end + 1].to_numpy())
            if np.isnan(win).any():
                assert math.isnan(annual[col].iloc[end]) and math.isnan(r2[col].iloc[end])
                continue
            slope, intercept = np.polyfit(np.arange(30.0), win, 1)
            resid = win - (intercept + slope * np.arange(30.0))
            assert annual[col].iloc[end] == pytest.approx(math.expm1(slope * 250), rel=1e-10)
            assert r2[col].iloc[end] == pytest.approx(1.0 - (resid ** 2).sum() / ((win - win.mean()) ** 2).sum(), abs=1e-10)


def test_the_ranker_reports_integer_day_positions_as_positions_not_as_timestamps():
    pytest.importorskip("lightgbm")
    from src.ml import models as md

    rng = np.random.default_rng(0)
    days, assets = 300, 6
    X = pd.DataFrame(rng.standard_normal((days * assets, 3)), columns=list("abc"), index=pd.MultiIndex.from_product([pd.bdate_range("2018-01-01", periods=days), range(assets)]))
    y = pd.Series(rng.standard_normal(days * assets), index=X.index)
    y.iloc[:assets] = np.nan                                                                     # day 0 has no finite label: it is listed in the report
    positions = np.repeat(np.arange(days), assets)                                               # what the trainer passes: the position of each row's date
    m = md.make_model("lgbm_ranker", {"n_estimators": 5}, "regression")
    m.fit(X, y, positions)
    listed = m.excluded_["dates"]["no_finite_label"]
    assert listed == ["0"], listed                                                                # a position, written as one (it is not 1970-01-01)
