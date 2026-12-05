"""Verification of the pre-existing scoring and conformal code against analytical benchmarks (audit rows S10.0.10, S10.0.11, S10.0.17): ``forecast.scoring``, ``ml.calibration`` and ``ml.contracts``.
These tests exercise the existing functions unchanged; they were written for this workstream and are not an independent verification pass."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.distributional import scoring as sc
from src.forecast import scoring as fs
from src.ml import calibration as cal
from src.ml import contracts as ct


def test_forecast_scoring_crps_is_the_fair_ensemble_formula_and_unbiased_in_the_ensemble_size():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(4000)
    exact = sc.crps_normal(y, 0.0, 1.0).mean()
    small = np.mean([fs.crps(rng.standard_normal((4000, 8)), y).mean() for _ in range(12)])             # a tiny ensemble: the fair form must still be unbiased
    plain = np.mean([fs.crps(rng.standard_normal((4000, 8)), y, fair=False).mean() for _ in range(12)])
    assert abs(small - exact) < 0.01 and plain > exact + 0.02                                            # the plain form is biased UP for small ensembles


def test_forecast_scoring_pinball_and_pit_agree_with_the_closed_forms():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(3000)
    draws = rng.standard_normal((3000, 5000))
    got = fs.pinball(draws, y, levels=(0.1, 0.5, 0.9)).mean(axis=0)
    ref = sc.pinball([0.1, 0.5, 0.9], np.tile(stats.norm.ppf([0.1, 0.5, 0.9]), (3000, 1)), y).mean(axis=0)
    assert np.allclose(got, ref, atol=0.01)
    assert np.abs(fs.pit(draws, y) - stats.norm.cdf(y)).max() < 0.05
    assert fs.pit(np.array([[1.0, 1.0, 2.0]]), np.array([1.0]))[0] == pytest.approx((0 + 0.5 * 2) / 3)         # a tie counts half


def test_forecast_scoring_interval_hits_and_miss_and_the_stretch_factor():
    rng = np.random.default_rng(2)
    y = 2.0 * rng.standard_normal(6000)                                                                    # forecasts say N(0, 1): twice too narrow
    draws = rng.standard_normal((6000, 2000))
    hit = fs.interval_hits(draws, y, 0.9).mean()
    assert hit == pytest.approx(2 * stats.norm.cdf(1.645 / 2) - 1, abs=0.02)
    stretch = fs.conformal_stretch(fs.interval_miss(draws, y, 0.9), 0.9)
    assert stretch == pytest.approx(2.0, rel=0.06)                                                         # the stretch that restores coverage is the true/forecast scale ratio
    assert np.isnan(fs.conformal_stretch(np.zeros(5), 0.9))
    assert fs.interval_miss(np.array([[-1.0, 1.0] * 50]), np.array([0.0]), 0.9)[0] == pytest.approx(-1.0, abs=0.05)   # the middle of a symmetric interval is -1 half-widths


def test_forecast_scoring_pit_histogram_and_binomial_and_ks_p():
    u = np.random.default_rng(3).random(4000)
    assert np.allclose(fs.pit_histogram(u, 10), 0.1, atol=0.03)
    assert fs.pit_p(u) > 1e-3 and fs.pit_p(u ** 3) < 1e-10
    h = np.random.default_rng(4).random(2000) < 0.05
    assert fs.binomial_p(h, 0.05) > 1e-3 and fs.binomial_p(h, 0.15) < 1e-10


def test_ml_calibration_pinball_and_interval_scores_match_the_scoring_module():
    rng = np.random.default_rng(5)
    y = rng.standard_normal(500)
    q = np.full(500, stats.norm.ppf(0.2))
    assert cal.pinball(q, y, 0.2) == pytest.approx(sc.pinball([0.2], q[:, None], y).mean())
    lo, hi = -np.ones(500) * 1.3, np.ones(500) * 1.3
    r = cal.interval_scores(lo, hi, y, 0.1)
    assert r["interval_score"] == pytest.approx(sc.interval_score(lo, hi, y, 0.1).mean()) and r["coverage"] == pytest.approx(((y >= lo) & (y <= hi)).mean())
    assert r["coverage_interval"][0] == pytest.approx(sc.wilson(int(r["coverage"] * 500), 500)[0], abs=1e-12)


def test_ml_calibration_rolling_split_conformal_covers_exchangeable_data_and_flags_that_it_has_no_guarantee():
    rng = np.random.default_rng(6)
    n = 3000
    y = pd.Series(rng.standard_normal(n))
    r = cal.rolling_split_conformal(pd.Series(np.zeros(n)), y, alpha=0.1, window=300, min_calibration=50, delay=1)
    lo, hi = r["scores"]["coverage_interval"]
    assert lo <= 0.9 <= hi + 0.005 and "none for time series" in r["guarantee"]
    r_h = cal.rolling_split_conformal(pd.Series(np.zeros(n)), pd.Series(np.where(np.arange(n) < n // 2, 1.0, 4.0) * y.to_numpy()), alpha=0.1, window=1000, min_calibration=50, delay=1)
    assert r_h["scores"]["coverage"] < 0.9                                                              # a variance shift: the rolling interval under-covers


def test_ml_calibration_rolling_split_conformal_uses_only_outcomes_older_than_the_delay():
    rng = np.random.default_rng(7)
    y = pd.Series(rng.standard_normal(400))
    z = pd.Series(np.zeros(400))
    a = cal.rolling_split_conformal(z, y, alpha=0.1, window=100, min_calibration=30, delay=3)
    y2 = y.copy()
    y2.iloc[200:] = 99.0
    b = cal.rolling_split_conformal(z, y2, alpha=0.1, window=100, min_calibration=30, delay=3)
    assert np.allclose(a["lower"].iloc[:203].dropna(), b["lower"].iloc[:203].dropna())                    # the interval at t reads outcomes up to t - delay: rows 200..202 see only rows <= 199


def test_ml_calibration_adaptive_conformal_bound_holds_on_every_sequence_tried():
    rng = np.random.default_rng(8)
    n = 2000
    for y in (rng.standard_normal(n), np.where(np.arange(n) % 2 == 0, 1e-3, 1e3) * np.sign(rng.standard_normal(n)), np.arange(n) / 50.0 * rng.standard_normal(n)):
        r = cal.adaptive_conformal(pd.Series(np.zeros(n)), pd.Series(y), alpha=0.1, gamma=0.02, window=200, min_calibration=30, delay=1)
        assert abs(r["average_miscoverage"] - 0.1) <= r["bound"] + 1e-12


def test_contracts_validate_quantiles_sorts_reports_the_crossing_share_and_refuses_bad_input():
    lv = [0.1, 0.5, 0.9]
    v = np.array([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [-1.0, 0.0, 1.0]])
    q, crossed = ct.validate_quantiles(lv, v)
    assert (np.diff(q, axis=1) >= 0).all() and crossed == pytest.approx(0.5) and np.array_equal(q[1], [0.0, 1.0, 2.0])
    with pytest.raises(ct.OutputContractError):
        ct.validate_quantiles(lv, v, repair=False)
    for bad_levels in ([0.5, 0.4], [0.0, 0.5], [0.5, 1.0]):
        with pytest.raises(ct.OutputContractError):
            ct.validate_quantiles(bad_levels, v[:, :2])
    with pytest.raises(ct.OutputContractError):
        ct.validate_quantiles(lv, np.where(v > 1.5, np.nan, v))
    assert ct.pinball_loss([0.0, 1.0], [1.0, 0.0], 0.1) == pytest.approx(0.5 * (0.9 * 1.0 + 0.1 * 1.0))


def test_contracts_validate_distribution_refuses_a_nonpositive_scale_and_a_mean_outside_the_interval():
    ok = pd.DataFrame({"mean": [0.0], "std": [1.0], "lower": [-1.6], "upper": [1.6]})
    assert ct.validate_distribution(ok) is ok
    for patch in ({"std": [0.0]}, {"mean": [3.0]}, {"upper": [np.nan]}):
        with pytest.raises(ct.OutputContractError):
            ct.validate_distribution(ok.assign(**patch))
    with pytest.raises(ct.OutputContractError):
        ct.validate_distribution(ok.drop(columns=["lower"]))
