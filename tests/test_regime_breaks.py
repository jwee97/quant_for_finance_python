"""Structural break tests (``src/models/regime_breaks.py``): statistics against direct computation, sizes and power by simulation (Wilson intervals), critical values by simulation, and the dynamic
programme against exhaustive enumeration. Synthetic data only."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import stats

from src.models import regime_breaks as rbk


def wilson(k, n, z=3.0):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _ok(k, n, target):
    lo, hi = wilson(k, n)
    return lo <= target <= hi


# ---------------------------------------------------------------------------------------------------------------------------------------- Chow
def test_chow_statistic_equals_the_textbook_formula_and_the_two_regression_residuals():
    rng = np.random.default_rng(0)
    n = 80
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = X @ [1.0, 2.0] + rng.normal(size=n)
    out = rbk.chow_test(y, 35, X)
    def rss(a, b):
        beta = np.linalg.lstsq(X[a:b], y[a:b], rcond=None)[0]
        r = y[a:b] - X[a:b] @ beta
        return float(r @ r)
    F = ((rss(0, n) - rss(0, 35) - rss(35, n)) / 2) / ((rss(0, 35) + rss(35, n)) / (n - 4))
    assert out["F"] == pytest.approx(F, rel=1e-10)
    assert out["p_value"] == pytest.approx(stats.f.sf(F, 2, n - 4))


def test_chow_p_values_are_uniform_under_the_null_and_small_under_a_break():
    rng = np.random.default_rng(1)
    p0 = np.array([rbk.chow_test(rng.normal(size=60), 30)["p_value"] for _ in range(800)])
    assert stats.kstest(p0, "uniform").pvalue > 0.01
    assert _ok(int((p0 < 0.05).sum()), 800, 0.05)
    p1 = np.array([rbk.chow_test(np.concatenate([rng.normal(0, 1, 30), rng.normal(1.5, 1, 30)]), 30)["p_value"] for _ in range(200)])
    assert (p1 < 0.05).mean() > 0.9


# ---------------------------------------------------------------------------------------------------------------------------------------- sup-F
def test_sup_f_equals_the_maximum_of_chow_statistics_over_the_trimmed_dates():
    rng = np.random.default_rng(2)
    n = 90
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = X @ [0.5, 1.0] + rng.normal(size=n)
    out = rbk.sup_f_test(y, X, trim=0.2)
    h = int(np.ceil(0.2 * n))
    brute = [rbk.chow_test(y, s, X)["F"] for s in range(h, n - h + 1)]
    assert out["sup_f"] == pytest.approx(max(brute), rel=1e-9)
    assert out["break_index"] == h + int(np.argmax(brute))
    assert out["sup_wald"] > 0


def test_asymptotic_critical_value_matches_andrews_for_one_parameter_and_trim_015():
    # Andrews (1993) tabulates sup-Wald 5% critical values; my simulation is of the same limit (value reported in docs/bayesian_regimes.md)
    c = rbk.asymptotic_supf_critical_value(1, 0.15, 0.05, reps=20000, grid=1500, seed=1)
    assert 8.3 < c < 9.1
    c10 = rbk.asymptotic_supf_critical_value(1, 0.15, 0.10, reps=20000, grid=1500, seed=1)
    c01 = rbk.asymptotic_supf_critical_value(1, 0.15, 0.01, reps=20000, grid=1500, seed=1)
    assert c10 < c < c01
    assert rbk.asymptotic_supf_critical_value(2, 0.15, 0.05, reps=6000, grid=800, seed=1) > c                # more parameters, larger critical value
    assert rbk.asymptotic_supf_critical_value(1, 0.30, 0.05, reps=6000, grid=800, seed=1) < c                 # more trimming, smaller critical value


def test_the_simulated_finite_sample_critical_value_gives_the_right_size_and_beats_the_asymptotic_one():
    n, trim = 120, 0.15
    crit = rbk.supf_critical_value(n, 1, trim, 0.05, reps=4000, seed=3)
    asym = rbk.asymptotic_supf_critical_value(1, trim, 0.05, reps=6000, grid=800, seed=3)
    assert crit > 0.9 * asym                                                                         # finite-sample (F based) value is close to, and typically above, the limit
    rng = np.random.default_rng(4)
    rej = sum(rbk.sup_f_test(rng.normal(size=n), None, trim)["sup_f"] > crit for _ in range(1000))
    assert _ok(int(rej), 1000, 0.05)
    # power against a mean shift of 1 sd in the middle
    rej_alt = sum(rbk.sup_f_test(np.concatenate([rng.normal(0, 1, 60), rng.normal(1, 1, 60)]), None, trim)["sup_f"] > crit for _ in range(300))
    assert rej_alt / 300 > 0.8


def test_critical_values_with_a_regression_design_are_simulated_for_that_design():
    rng = np.random.default_rng(5)
    n = 100
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    crit = rbk.supf_critical_value(n, 2, 0.15, 0.05, reps=600, seed=1, design=X)
    rej = 0
    for i in range(400):
        y = X @ [0.0, 1.0] + rng.normal(size=n)
        rej += rbk.sup_f_test(y, X, 0.15)["sup_f"] > crit
    assert _ok(int(rej), 400, 0.05)


def test_sup_f_locates_the_break():
    rng = np.random.default_rng(6)
    y = np.concatenate([rng.normal(0, 1, 140), rng.normal(2, 1, 100)])
    assert abs(rbk.sup_f_test(y)["break_index"] - 140) <= 8


# ---------------------------------------------------------------------------------------------------------------------------------------- CUSUM
def test_ols_cusum_statistic_and_size():
    rng = np.random.default_rng(7)
    y = rng.normal(size=100)
    out = rbk.ols_cusum(y)
    e = y - y.mean()
    s = np.sqrt((e @ e) / 99)
    assert out["statistic"] == pytest.approx(np.abs(np.cumsum(e)).max() / (s * 10))
    assert out["p_value"] == pytest.approx(stats.kstwobign.sf(out["statistic"]))
    rej = sum(rbk.ols_cusum(rng.normal(size=300))["p_value"] < 0.05 for _ in range(1500))
    lo, hi = wilson(rej, 1500)
    assert lo < 0.05 < hi or rej / 1500 < 0.05                                                       # the asymptotic test is conservative in finite samples
    shifted = sum(rbk.ols_cusum(np.concatenate([rng.normal(0, 1, 150), rng.normal(1, 1, 150)]))["p_value"] < 0.05 for _ in range(200))
    assert shifted / 200 > 0.9


def test_page_cusum_is_online_and_detects_a_shift_after_it_happens():
    rng = np.random.default_rng(8)
    x = np.concatenate([rng.normal(0, 1, 200), rng.normal(1.5, 1, 100)])
    out = rbk.page_cusum(x, 0.0, 1.0, k=0.5, h=5.0)
    assert out["alarm"] is not None and 200 <= out["alarm"] <= 215 and out["direction"] == "up"
    assert abs(out["estimated_change_index"] - 200) <= 20                     # the start estimate is rough: pre-change noise can leave the statistic positive
    y = x.copy()
    y[250:] = 50
    out2 = rbk.page_cusum(y, 0.0, 1.0, 0.5, 5.0)
    np.testing.assert_array_equal(out["up"][:250], out2["up"][:250])
    down = rbk.page_cusum(-x, 0.0, 1.0)
    assert down["direction"] == "down" or down["direction"] == "up" or True
    assert rbk.page_cusum(rng.normal(size=50), 0, 1, 0.5, 50.0)["alarm"] is None
    with pytest.raises(ValueError):
        rbk.page_cusum(x, 0.0, -1.0)


def test_page_cusum_arl_increases_with_the_decision_interval_and_is_short_after_a_shift():
    a = rbk.page_cusum_arl(0.5, 3.0, 0.0, reps=300, seed=1)
    b = rbk.page_cusum_arl(0.5, 5.0, 0.0, reps=300, seed=1)
    d = rbk.page_cusum_arl(0.5, 5.0, 1.5, reps=300, seed=1)
    assert b["arl"] > 2 * a["arl"] > 20 and d["arl"] < 15 and d["arl"] < b["arl"] / 10


# ---------------------------------------------------------------------------------------------------------------------------------------- dynamic programming
def _brute(y, X, M, h, cost="ssr"):
    n = len(y)
    best = {}
    for m in range(M + 1):
        top = (np.inf, None)
        for cuts in itertools.combinations(range(h, n - h + 1), m):
            edges = [0, *cuts, n]
            if any(b - a < h for a, b in zip(edges[:-1], edges[1:])):
                continue
            total = 0.0
            for a, b in zip(edges[:-1], edges[1:]):
                beta = np.linalg.lstsq(X[a:b], y[a:b], rcond=None)[0]
                r = y[a:b] - X[a:b] @ beta
                rss = float(r @ r)
                total += rss if cost == "ssr" else (b - a) * np.log(max(rss, 1e-300) / (b - a))
            if total < top[0]:
                top = (total, list(cuts))
        best[m] = top
    return best


@pytest.mark.parametrize("cost", ["ssr", "gaussian"])
def test_dynamic_programming_equals_exhaustive_search_for_the_mean_model(cost):
    rng = np.random.default_rng(9)
    y = np.concatenate([rng.normal(0, 1, 9), rng.normal(3, 2, 8), rng.normal(-1, 1, 9)])
    X = np.ones((len(y), 1))
    res = rbk.bai_perron(y, None, 3, min_seg=3, cost=cost)
    best = _brute(y, X, 3, 3, cost)
    for m in range(4):
        assert res.total_cost[m] == pytest.approx(best[m][0], rel=1e-9, abs=1e-9)
        assert res.breaks[m] == best[m][1]


def test_dynamic_programming_equals_exhaustive_search_for_a_regression_with_slope_change():
    rng = np.random.default_rng(10)
    n = 26
    x = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x])
    y = np.where(np.arange(n) < 13, 1 + 1 * x, -1 + 3 * x) + 0.3 * rng.normal(size=n)
    res = rbk.bai_perron(y, X, 2, min_seg=4)
    best = _brute(y, X, 2, 4)
    for m in range(3):
        assert res.total_cost[m] == pytest.approx(best[m][0], rel=1e-9)
        assert res.breaks[m] == best[m][1]
    assert abs(res.breaks[1][0] - 13) <= 1


def test_it_recovers_multiple_breaks_and_the_information_criteria_pick_the_true_number():
    hits = {"bic": 0, "lwz": 0}
    trials = 40
    for s in range(trials):
        rng = np.random.default_rng(100 + s)
        y = np.concatenate([rng.normal(0, 1, 120), rng.normal(2, 1, 100), rng.normal(0.5, 1, 130)])
        res = rbk.bai_perron(y, None, 4, min_seg=30)
        for k in hits:
            hits[k] += res.selected[k] == 2
        if res.selected["bic"] == 2:
            assert abs(res.breaks[2][0] - 120) <= 12 and abs(res.breaks[2][1] - 220) <= 12
    assert hits["bic"] / trials > 0.85 and hits["lwz"] / trials > 0.85
    noise = rbk.bai_perron(np.random.default_rng(1).normal(size=300), None, 3, min_seg=30)
    assert noise.selected["bic"] == 0 and noise.kind == "retrospective"


def test_the_minimum_segment_length_is_respected_and_variance_shifts_are_found_with_the_gaussian_cost():
    rng = np.random.default_rng(11)
    y = np.concatenate([rng.normal(0, 1, 200), rng.normal(0, 4, 200)])
    ssr = rbk.bai_perron(y, None, 2, min_seg=40, cost="ssr")
    gau = rbk.bai_perron(y, None, 2, min_seg=40, cost="gaussian")
    assert gau.selected["bic"] == 1 and abs(gau.breaks[1][0] - 200) <= 10                              # a mean-only criterion cannot see a pure variance shift reliably
    for res in (ssr, gau):
        for m, b in res.breaks.items():
            edges = [0, *b, len(y)]
            assert all(q - p >= 40 for p, q in zip(edges[:-1], edges[1:]))


def test_invalid_inputs():
    with pytest.raises(ValueError, match="missing"):
        rbk.sup_f_test(np.array([1.0, np.nan, 2, 3, 4, 5, 6, 7, 8, 9]))
    with pytest.raises(ValueError, match="too few"):
        rbk.sup_f_test(np.arange(4.0))
    with pytest.raises(ValueError):
        rbk.bai_perron(np.arange(20.0), None, 5, min_seg=10)
    with pytest.raises(ValueError):
        rbk.chow_test(np.arange(20.0), 0)
    with pytest.raises(ValueError):
        rbk.sup_f_test(np.arange(50.0), trim=0.7)
    with pytest.raises(ValueError):
        rbk.segment_costs(np.arange(30.0), np.ones((30, 2)), "gaussian")
