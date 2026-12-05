"""Conformal prediction for time series and recalibration: the exact finite-sample rank, coverage under exchangeability by simulation, CQR and scaled scores, the ACI bound on adversarial sequences, failure
under a shift (reported), point-in-time behaviour, weighted conformal under drift, PIT recalibration and invalid input."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from src.distributional import conformal as cf
from src.distributional import quantile as qm
from src.distributional import scoring as sc
from src.distributional import sim
from src.distributional.predictive import Normal


def _wilson_contains(k, n, p, level=0.99):
    lo, hi = sc.wilson(k, n, level)
    return lo <= p <= hi


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ quantile and split conformal
def test_the_conformal_quantile_is_the_ceil_rank_order_statistic_and_infinite_when_the_rank_exceeds_n():
    s = np.arange(1.0, 20.0)                                                                  # n = 19
    assert cf.conformal_quantile(s, 0.1) == 18.0                                              # ceil(20 * 0.9) = 18
    assert cf.conformal_quantile(s, 0.05) == 19.0                                             # ceil(20 * 0.95) = 19 = n
    assert cf.conformal_quantile(s, 0.04) == float("inf")                                     # ceil(20 * 0.96) = 20 > n
    assert cf.conformal_quantile([], 0.1) == float("inf")


def test_uniform_weights_reproduce_the_unweighted_quantile_and_decay_weights_lean_on_recent_scores():
    rng = np.random.default_rng(0)
    s = rng.exponential(1.0, 57)
    for a in (0.05, 0.1, 0.3):
        assert cf.conformal_quantile(s, a, np.ones(57)) == cf.conformal_quantile(s, a)
    old_big = np.r_[np.full(30, 10.0), np.full(30, 1.0)]                                      # the old half is large, the recent half small
    assert cf.conformal_quantile(old_big, 0.2, 0.9 ** np.arange(59, -1, -1)) < cf.conformal_quantile(old_big, 0.2)


def test_split_conformal_has_exactly_the_stated_coverage_under_exchangeability():
    """n = 99 calibration points, alpha = 0.1: k = ceil(100 * 0.9) = 90 and the expected coverage is k / (n + 1) = 0.9 exactly. 6000 independent (calibration set, test point) pairs."""
    rng = np.random.default_rng(1)
    hits, reps = 0, 6000
    for _ in range(reps):
        cal, test = rng.standard_normal(99), rng.standard_normal()
        r = cf.split_conformal(np.zeros(99), cal, np.zeros(1), 0.1)
        hits += int(r["lower"][0] <= test <= r["upper"][0])
    assert _wilson_contains(hits, reps, 0.9), hits / reps


def test_cqr_repairs_a_miscalibrated_quantile_model_and_adapts_to_the_scale():
    tr, te = sim.simulate("hetero", 4000, seed=2), sim.simulate("hetero", 4000, seed=3)
    cal_X, cal_y = tr["X"][2000:], tr["y"][2000:]
    o_cal, o_te = tr["oracle"].quantile([0.05, 0.95])[2000:], te["oracle"].quantile([0.05, 0.95])
    mid_c, mid_t = o_cal.mean(axis=1, keepdims=True), o_te.mean(axis=1, keepdims=True)
    narrow_c, narrow_t = mid_c + 0.5 * (o_cal - mid_c), mid_t + 0.5 * (o_te - mid_t)           # an over-confident base model: half the width
    raw = sc.coverage_report(te["y"], narrow_t[:, 0], narrow_t[:, 1], 0.9)
    r = cf.split_conformal(None, cal_y, None, 0.1, score="cqr", lo_cal=narrow_c[:, 0], hi_cal=narrow_c[:, 1], lo_test=narrow_t[:, 0], hi_test=narrow_t[:, 1])
    cov = sc.coverage_report(te["y"], r["lower"], r["upper"], 0.9)
    assert raw["coverage"] < 0.75 and abs(cov["coverage"] - 0.9) < 0.02
    vol = np.exp(0.5 * te["X"][:, 1])
    calm = vol < np.median(vol)
    hit = (te["y"] >= r["lower"]) & (te["y"] <= r["upper"])
    assert abs(hit[calm].mean() - 0.9) < 0.1 and abs(hit[~calm].mean() - 0.9) < 0.1            # the base model's shape is kept, so conditional coverage is roughly even


def test_a_scaled_score_covers_evenly_across_the_scale_where_an_absolute_score_does_not():
    tr, te = sim.simulate("hetero", 6000, seed=4), sim.simulate("hetero", 6000, seed=5)
    o_c, o_t = tr["oracle"], te["oracle"]
    a = cf.split_conformal(o_c.mu, tr["y"], o_t.mu, 0.1, "abs")
    b = cf.split_conformal(o_c.mu, tr["y"], o_t.mu, 0.1, "scaled", o_c.sigma, o_t.sigma)
    calm = o_t.sigma < np.median(o_t.sigma)
    hit = lambda r: (te["y"] >= r["lower"]) & (te["y"] <= r["upper"])
    ha, hb = hit(a), hit(b)
    assert abs(hb[calm].mean() - 0.9) < 0.025 and abs(hb[~calm].mean() - 0.9) < 0.025
    assert ha[calm].mean() > 0.97 and ha[~calm].mean() < 0.85                                  # the constant width over-covers calm periods and under-covers volatile ones


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ online / time series
def _shift_series(n=4000, shift_at=2000, s1=1.0, s2=3.0, seed=0):
    rng = np.random.default_rng(seed)
    s = np.where(np.arange(n) < shift_at, s1, s2)
    return s * rng.standard_normal(n)


def test_aci_long_run_error_obeys_the_gibbs_candes_bound_on_adversarial_sequences():
    n, alpha = 3000, 0.1
    rng = np.random.default_rng(1)
    seqs = {"iid": rng.standard_normal(n), "growing": np.arange(n) / 100.0 * rng.standard_normal(n), "all_huge": np.full(n, 1e6) * np.sign(rng.standard_normal(n)),
            "alternating": np.where(np.arange(n) % 2 == 0, 1e-3, 1e3), "zeros": np.zeros(n) + 1e-9 * rng.standard_normal(n), "shift": _shift_series(n, 1500, 1.0, 10.0, 2)}
    for name, y in seqs.items():
        for gamma in (0.005, 0.02, 0.1):
            r = cf.online_conformal(y, np.zeros(n), alpha, "aci", "abs", window=250, gamma=gamma)
            assert r["aci_bound_met"], (name, gamma, r["aci_gap"], r["aci_bound"])
            assert np.isfinite(r["alpha_path"][~np.isnan(r["alpha_path"])]).all() and r["alpha_path"][~np.isnan(r["alpha_path"])].min() >= -gamma - 1e-9 and r["alpha_path"][~np.isnan(r["alpha_path"])].max() <= 1 + gamma + 1e-9


def test_the_existing_platform_aci_obeys_the_same_bound_and_agrees_with_this_implementation_on_coverage():
    import pandas as pd

    from src.ml.calibration import adaptive_conformal

    y = _shift_series(3000, 1500, 1.0, 4.0, 3)
    r_old = adaptive_conformal(pd.Series(np.zeros(3000)), pd.Series(y), alpha=0.1, gamma=0.02, window=250, min_calibration=30, delay=1)
    assert abs(r_old["average_miscoverage"] - 0.1) <= r_old["bound"]
    r_new = cf.online_conformal(y, np.zeros(3000), 0.1, "aci", "abs", window=250, min_calibration=30, delay=1, gamma=0.02)
    assert abs(r_new["miss"][~np.isnan(r_new["miss"])].mean() - r_old["average_miscoverage"]) < 0.02


def test_rolling_split_conformal_loses_coverage_after_a_variance_shift_and_aci_recovers_faster_but_not_at_once():
    """Reported: right after a 3x volatility jump the plain rolling method misses about two thirds of outcomes and ACI (gamma = 0.005) still misses far more than 10% in the first 50 days (its guarantee is about
    the long-run average, not the coverage inside a regime); ACI recovers faster and its whole-sample average is within the bound."""
    y = _shift_series(4000, 2000, 1.0, 3.0, 4)
    split = cf.online_conformal(y, np.zeros(4000), 0.1, "split", window=500, delay=1)
    aci = cf.online_conformal(y, np.zeros(4000), 0.1, "aci", window=500, delay=1, gamma=0.005)
    first = slice(2000, 2050)
    assert np.nanmean(split["miss"][first]) > 0.5 and np.nanmean(aci["miss"][first]) > 0.3
    assert np.nanmean(aci["miss"][first]) < np.nanmean(split["miss"][first])
    assert np.nanmean(aci["miss"][2000:2200]) < np.nanmean(split["miss"][2000:2200])
    assert abs(np.nanmean(aci["miss"]) - 0.1) <= aci["aci_bound"]
    assert abs(np.nanmean(split["miss"][3000:]) - 0.1) < 0.04                                  # once the window has refilled with post-shift scores the plain method recovers by itself


def test_exchangeable_series_online_split_coverage_is_nominal():
    y = np.random.default_rng(5).standard_normal(6000)
    r = cf.online_conformal(y, np.zeros(6000), 0.1, "split", window=500)
    lo, hi = r["coverage_interval"]
    assert lo <= 0.9 <= hi + 0.005, (r["coverage"], lo, hi)


def test_weighted_conformal_follows_a_drifting_scale_better_than_a_long_uniform_window():
    n = 5000
    scale = np.linspace(1.0, 4.0, n)
    y = scale * np.random.default_rng(6).standard_normal(n)
    plain = cf.online_conformal(y, np.zeros(n), 0.1, "split", window=2000)
    wtd = cf.online_conformal(y, np.zeros(n), 0.1, "weighted", window=2000, decay=0.99)
    assert abs(wtd["coverage"] - 0.9) < abs(plain["coverage"] - 0.9) and plain["coverage"] < 0.87 and abs(wtd["coverage"] - 0.9) < 0.03


def test_intervals_at_t_use_only_outcomes_at_least_delay_periods_old():
    """Point in time: rewrite every outcome after t0 and the intervals up to t0 do not move (the outcome at t is read only for the miss indicator that moves the NEXT alpha)."""
    n, t0 = 1500, 900
    y = _shift_series(n, 700, 1.0, 2.0, 7)
    mid = np.zeros(n)
    for method in ("split", "weighted", "aci"):
        for delay in (1, 5):
            a = cf.online_conformal(y, mid, 0.1, method, window=300, delay=delay, gamma=0.02)
            y2 = y.copy()
            y2[t0 + 1:] = 50 * np.random.default_rng(8).standard_normal(n - t0 - 1)
            b = cf.online_conformal(y2, mid, 0.1, method, window=300, delay=delay, gamma=0.02)
            assert np.array_equal(a["lower"][:t0 + 1], b["lower"][:t0 + 1], equal_nan=True) and np.array_equal(a["upper"][:t0 + 1], b["upper"][:t0 + 1], equal_nan=True), (method, delay)


def test_a_longer_delay_means_staler_calibration_and_the_first_intervals_start_later():
    y = np.random.default_rng(9).standard_normal(500)
    a = cf.online_conformal(y, np.zeros(500), 0.1, "split", window=200, min_calibration=30, delay=1)
    b = cf.online_conformal(y, np.zeros(500), 0.1, "split", window=200, min_calibration=30, delay=20)
    assert np.isnan(a["lower"][:30]).all() and not np.isnan(a["lower"][30]) and np.isnan(b["lower"][:49]).all() and not np.isnan(b["lower"][50])


def test_online_cqr_and_scaled_scores_run_and_cover():
    tr = sim.simulate("hetero", 3000, seed=10)
    o = tr["oracle"]
    q = o.quantile([0.05, 0.95])
    r = cf.online_conformal(tr["y"], alpha=0.1, method="aci", score="cqr", lo=0.6 * q[:, 0], hi=0.6 * q[:, 1], window=500, gamma=0.01)
    assert r["aci_bound_met"] and abs(r["coverage"] - 0.9) < 0.03
    r2 = cf.online_conformal(tr["y"], o.mu, 0.1, "split", "scaled", scale=o.sigma, window=500)
    assert abs(r2["coverage"] - 0.9) < 0.03


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ recalibration
def test_pit_recalibration_makes_an_overconfident_forecast_calibrated_out_of_sample():
    rng = np.random.default_rng(11)
    n = 6000
    sig = np.exp(0.4 * rng.standard_normal(n))
    y = sig * rng.standard_normal(n)
    pred = Normal(np.zeros(n), 0.6 * sig)                                                       # intervals 40% too narrow
    pit = pred.pit(y)
    rec = cf.PITRecalibrator().fit(pit[:3000])
    test = slice(3000, None)
    before, after = pit[test], rec.pit(pred.subset(np.arange(3000, n)), y[test])
    assert stats.kstest(before, "uniform").pvalue < 1e-10 and stats.kstest(after, "uniform").pvalue > 1e-3
    q = rec.quantile(pred.subset(np.arange(3000, n)), [0.05, 0.95])
    cov = ((y[test] >= q[:, 0]) & (y[test] <= q[:, 1])).mean()
    assert abs(cov - 0.9) < 0.02 and sc.pinball([0.05, 0.95], q, y[test]).mean() < sc.pinball([0.05, 0.95], pred.subset(np.arange(3000, n)).quantile([0.05, 0.95]), y[test]).mean()


def test_recalibration_leaves_a_calibrated_forecast_alone():
    rng = np.random.default_rng(12)
    y = rng.standard_normal(4000)
    pred = Normal(np.zeros(4000), np.ones(4000))
    rec = cf.PITRecalibrator().fit(pred.subset(np.arange(2000)).pit(y[:2000]))
    q = rec.quantile(pred.subset(np.arange(2000, 4000)), [0.05, 0.5, 0.95])
    assert np.abs(q.mean(axis=0) - stats.norm.ppf([0.05, 0.5, 0.95])).max() < 0.12


def test_calibrate_intervals_stretches_narrow_intervals_and_reports_before_and_after():
    rng = np.random.default_rng(13)
    n = 3000
    sig = np.exp(0.3 * rng.standard_normal(n))
    y = sig * rng.standard_normal(n)
    r = cf.calibrate_intervals(y, -1.0 * sig, 1.0 * sig, 0.9)                                    # +-1 sigma is a 68% interval being sold as 90%
    assert r["stretch"] > 1.4 and r["before"]["coverage"] < 0.75 and abs(r["after"]["coverage"] - 0.9) < 0.03


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ invalid input
def test_invalid_conformal_input_is_refused():
    y, z = np.random.default_rng(14).standard_normal(100), np.zeros(100)
    for kw in (dict(method="bayes"), dict(score="cqr"), dict(alpha=1.5), dict(window=3), dict(delay=0), dict(gamma=0.0), dict(decay=0.1), dict(min_calibration=1000)):
        with pytest.raises(ValueError):
            cf.online_conformal(y, z, **{"alpha": 0.1, **kw})
    with pytest.raises(ValueError):
        cf.online_conformal(y, z[:50], 0.1)
    with pytest.raises(ValueError):
        cf.online_conformal(y, z, 0.1, score="scaled", scale=-np.ones(100))
    with pytest.raises(ValueError):
        cf.conformal_quantile([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        cf.conformal_quantile([1.0, 2.0], 0.1, [1.0])
    with pytest.raises(ValueError):
        cf.conformal_quantile([1.0, float("nan")], 0.1)
    with pytest.raises(ValueError):
        cf.PITRecalibrator(min_pits=5)
    with pytest.raises(ValueError):
        cf.PITRecalibrator().fit(np.r_[np.random.default_rng(0).random(100), 1.5])
    with pytest.raises(ValueError):
        cf.split_conformal(z, y, z, 0.1, score="nonsense")
