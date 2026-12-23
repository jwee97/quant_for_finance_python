"""Unified dependent-resampling interface (P28.5.01 consolidation, P28.5.02 support): delegation equivalence, block-length distribution, Politis-White analytic check, the serial-correlation guard."""
from __future__ import annotations

import numpy as np
import pytest

from src.probability import resampling as rs
from src.stats import inference as si
from src.validation import dependent_resampling as dr
from src.validation import multiple_testing as mt
from src.validation.dm_tests import InferenceError


def _ar1(n, rho, seed):
    e = np.random.default_rng(seed).standard_normal(n + 200)
    x = np.zeros(n + 200)
    for t in range(1, n + 200):
        x[t] = rho * x[t - 1] + e[t]
    return x[200:]


@pytest.mark.parametrize("kind", ["iid", "moving", "circular", "stationary"])
def test_same_seed_gives_identical_indices_from_the_interface_and_the_kernel(kind):
    for seed in (0, 3, 99):
        assert np.array_equal(dr.resample_indices(200, kind, 7.0, seed), rs.bootstrap_indices(200, kind, 7.0, seed))


def test_bootstrap_means_is_the_multiple_testing_kernel_unchanged():
    x = np.random.default_rng(1).standard_normal((120, 3))
    assert np.array_equal(dr.bootstrap_means(x, 50, 5.0, 4), mt.bootstrap_means(x, 50, 5.0, 4))


def test_interval_equals_the_stats_inference_bootstrap_ci_for_the_same_settings():
    x = _ar1(300, 0.5, 1)
    r = dr.dependent_interval(x, "mean", "stationary", 0.95, block=8.0, n_boot=200, seed=5)
    ref = si.bootstrap_ci(x, lambda z: float(np.mean(z)), alpha=0.05, n_boot=200, method="percentile", resample="stationary", block=8.0, seed=5)
    assert (r["lower"], r["upper"]) == pytest.approx((ref["lower"], ref["upper"]), abs=1e-12)


def test_subsampling_and_wild_delegate():
    x = _ar1(300, 0.3, 2)
    r = dr.dependent_interval(x, "mean", "subsampling", 0.9, block=40)
    res = rs.subsample_statistics(x, np.mean, 40, 0.5)
    assert (r["lower"], r["upper"]) == pytest.approx(rs.subsample_ci(res, 0.10), abs=1e-12)
    assert np.array_equal(dr.wild_multipliers(50, "mammen", 3), rs.wild_bootstrap_multipliers(50, "mammen", 3))


def test_stationary_block_lengths_are_geometric_with_the_requested_mean():
    """Distribution test: run lengths of consecutive indices (i, i+1 mod n) in a long stationary draw are geometric with mean b (Politis-Romano 1994)."""
    n, b = 200_000, 10.0
    idx = dr.resample_indices(n, "stationary", b, 0)
    cont = (np.diff(idx) % n == 1)
    starts = np.flatnonzero(~cont) + 1
    runs = np.diff(np.concatenate([[0], starts, [n]]))
    assert abs(runs.mean() - b) / b < 0.03
    assert abs(np.mean(runs == 1) - 1 / b) < 0.01                                 # P(length 1) = 1/b for a geometric(1/b) length


def test_politis_white_estimate_tracks_the_analytic_ar1_value():
    for rho, tol in ((0.5, 0.45), (0.8, 0.45)):
        est = np.mean([rs.optimal_block_length(_ar1(2000, rho, s), "stationary") for s in range(40)])
        ref = dr.politis_white_ar1(rho, 2000, "stationary")
        assert abs(est - ref) / ref < tol, (rho, est, ref)
    assert dr.politis_white_ar1(0.9, 500) > dr.politis_white_ar1(0.5, 500) > dr.politis_white_ar1(0.1, 500) >= 1.0


def test_iid_interval_is_refused_for_a_serially_correlated_series_and_allowed_for_white_noise():
    with pytest.raises(InferenceError, match="serially correlated"):
        dr.dependent_interval(_ar1(300, 0.6, 3), "mean", "iid")
    dr.dependent_interval(np.random.default_rng(0).standard_normal(300), "mean", "iid", n_boot=99)
    assert dr.ljung_box(_ar1(300, 0.6, 3))["p_value"] < 1e-6
    assert dr.dependent_interval(_ar1(300, 0.6, 3), "mean", "iid", n_boot=99, guard_iid=False)["method"] == "iid"      # explicit opt-out for the negative-control studies


def test_negative_control_iid_bootstrap_undercovers_on_ar1_and_block_covers_better():
    reps, n, rho = 120, 200, 0.8
    cov = {"iid": 0, "stationary": 0}
    for s in range(reps):
        x = _ar1(n, rho, 1000 + s)
        for m in cov:
            r = dr.dependent_interval(x, "mean", m, n_boot=149, seed=s, guard_iid=False)
            cov[m] += r["lower"] <= 0 <= r["upper"]
    assert cov["iid"] / reps < 0.80 and cov["stationary"] > cov["iid"] + 8      # iid visibly fails; blocks improve (rho = 0.8, n = 200)


def test_refusals():
    x = _ar1(100, 0.2, 1)
    for bad in ("tapered", "sieve"):
        with pytest.raises(InferenceError, match="no implementation|not implemented"):
            dr.dependent_interval(x, "mean", bad)
    for kw in ({"method": "bogus"}, {"statistic": "median"}, {"level": 1.5}, {"level": True}, {"n_boot": 0}, {"n_boot": True}, {"n_boot": -3}, {"n_boot": 1.5}, {"n_boot": float("nan")}):
        with pytest.raises(ValueError):
            dr.dependent_interval(x, **kw)
    for bad in (np.array([1.0, float("nan")] * 20), [True] * 40, [1.0] * 5, []):
        with pytest.raises(ValueError):
            dr.dependent_interval(bad)
    with pytest.raises(ValueError):
        dr.resample_indices(-5)
    with pytest.raises(ValueError):
        dr.ljung_box(x, max_lag=-1)
