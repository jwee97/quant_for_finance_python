"""Independent verification of ``src/models/regime_breaks.py``: Chow, sup-F, OLS-CUSUM, Page CUSUM and the Bai-Perron dynamic programme against direct computation, statsmodels,
exhaustive search and classical ARL values."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest
from scipy import stats

from src.models import regime_breaks as rbk

warnings.filterwarnings("ignore")


def ols_rss(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return float(r @ r)


# ----------------------------------------------------------------------------------------------------------------------------------------------- Chow, sup-F
@pytest.mark.parametrize("p", [1, 2, 3])
def test_chow_equals_the_dummy_variable_regression_f_test(p):
    rng = np.random.default_rng(p)
    n, s = 60, 27
    X = np.column_stack([np.ones(n)] + [rng.normal(size=n) for _ in range(p - 1)])
    y = X @ np.arange(1, p + 1) + rng.normal(size=n) + (np.arange(n) >= s) * 0.8
    out = rbk.chow_test(y, s, X if p > 1 else None)
    # restricted vs unrestricted via interacted dummies, F computed by hand
    D = (np.arange(n) >= s).astype(float)[:, None]
    Xu = np.hstack([X, X * D])
    F = ((ols_rss(y, X) - ols_rss(y, Xu)) / p) / (ols_rss(y, Xu) / (n - 2 * p))
    assert abs(out["F"] - F) < 1e-9 and abs(out["p_value"] - stats.f.sf(F, p, n - 2 * p)) < 1e-12


def test_sup_f_equals_the_maximum_of_chow_statistics_over_the_trimmed_range_and_wald_relation():
    rng = np.random.default_rng(0)
    n, trim = 80, 0.2
    y = np.concatenate([rng.normal(0, 1, 50), rng.normal(1.5, 1, 30)])
    st = rbk.sup_f_test(y, None, trim)
    h = int(np.ceil(trim * n))
    Fs = {s: rbk.chow_test(y, s)["F"] for s in range(h, n - h + 1)}
    assert abs(st["sup_f"] - max(Fs.values())) < 1e-9 and st["break_index"] == max(Fs, key=Fs.get)
    assert np.allclose(st["f_path"], [Fs[s] for s in st["candidates"]], atol=1e-9)
    assert st["candidates"][0] == h and st["candidates"][-1] == n - h
    # sup-Wald = n (RSS_r - RSS_u)/RSS_u, i.e. F * n / (n - 2) for p = 1
    assert abs(st["sup_wald"] - st["sup_f"] * n / (n - 2)) < 1e-9


def test_sup_f_with_regressors_equals_brute_force_over_dates():
    rng = np.random.default_rng(1)
    n = 70
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = X @ [1.0, 2.0] + rng.normal(size=n)
    y[40:] += 1.5 * X[40:, 1]
    st = rbk.sup_f_test(y, X, 0.15)
    h = int(np.ceil(0.15 * n))
    best = max(((ols_rss(y, X) - ols_rss(y[:s], X[:s]) - ols_rss(y[s:], X[s:])) / 2) / ((ols_rss(y[:s], X[:s]) + ols_rss(y[s:], X[s:])) / (n - 4)) for s in range(h, n - h + 1))
    assert abs(st["sup_f"] - best) < 1e-9


def test_finite_sample_critical_value_has_5_percent_size_and_matches_a_separate_simulation():
    n = 60
    crit = rbk.supf_critical_value(n, 1, 0.15, 0.05, reps=6000, seed=1)
    rng = np.random.default_rng(99)
    rej = np.mean([rbk.sup_f_test(rng.normal(3.0, 2.0, n), None, 0.15)["sup_f"] > crit for _ in range(2500)])        # location and scale are nuisance parameters: pivotal
    se = np.sqrt(0.05 * 0.95 / 2500)
    assert abs(rej - 0.05) < 4 * se + 0.004, rej
    crit2 = rbk.supf_critical_value(n, 1, 0.15, 0.05, reps=6000, seed=2)
    assert abs(crit - crit2) / crit < 0.06
    # design-based critical value with p=2 (non-constant regressors) is also pivotal
    rng = np.random.default_rng(5)
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    crit_d = rbk.supf_critical_value(n, 2, 0.15, 0.05, reps=2500, seed=3, design=X)
    rej_d = np.mean([rbk.sup_f_test(X @ [0.5, -1.0] + rng.normal(0, 1.7, n), X, 0.15)["sup_f"] > crit_d for _ in range(1500)])
    assert abs(rej_d - 0.05) < 4 * np.sqrt(0.05 * 0.95 / 1500) + 0.005, rej_d


def test_asymptotic_sup_wald_critical_values_against_an_independent_high_resolution_simulation():
    """Own simulation of sup_{l in [.15,.85]} B(l)^2 / (l(1-l)) on a 4000-point grid. The grid underestimates the continuous sup, so the author's coarser grid sits below mine; they must be close,
    and the 5% value must be in the range of Andrews' published value (about 8.85 as I recall it: NOT retrieved, so only a range check)."""
    rng = np.random.default_rng(7)
    grid, reps = 4000, 6000
    l = np.arange(1, grid) / grid
    sel = (l >= 0.15) & (l <= 0.85)
    vals = []
    for _ in range(reps // 500):
        w = np.cumsum(rng.standard_normal((500, grid)), axis=1) / np.sqrt(grid)
        b = w[:, :-1] - l[None, :] * w[:, -1:]
        vals.append(((b ** 2) / (l * (1 - l)))[:, sel].max(1))
    mine = np.quantile(np.concatenate(vals), [0.90, 0.95, 0.99])
    ours = [rbk.asymptotic_supf_critical_value(1, 0.15, a, reps=8000, grid=1000, seed=3) for a in (0.10, 0.05, 0.01)]
    assert np.allclose(ours, mine, rtol=0.07), (ours, mine)
    assert 8.0 < mine[1] < 9.4


# ----------------------------------------------------------------------------------------------------------------------------------------------- CUSUM
def test_ols_cusum_equals_statsmodels_breaks_cusumolsresid():
    from statsmodels.stats.diagnostic import breaks_cusumolsresid

    rng = np.random.default_rng(2)
    y = np.concatenate([rng.normal(0, 1, 70), rng.normal(1.2, 1, 50)])
    ours = rbk.ols_cusum(y)
    resid = y - y.mean()
    sup_b, pval, _ = breaks_cusumolsresid(resid, ddof=1)
    assert abs(ours["statistic"] - sup_b) < 1e-10 and abs(ours["p_value"] - pval) < 1e-12
    # with regressors
    X = np.column_stack([np.ones(120), rng.normal(size=120)])
    y2 = X @ [1, 2] + rng.normal(size=120)
    res2 = y2 - X @ np.linalg.lstsq(X, y2, rcond=None)[0]
    sup2, p2, _ = breaks_cusumolsresid(res2, ddof=2)
    o2 = rbk.ols_cusum(y2, X)
    assert abs(o2["statistic"] - sup2) < 1e-10 and abs(o2["p_value"] - p2) < 1e-12


def test_ols_cusum_size_under_the_null_is_near_nominal_and_it_has_power_against_a_mean_shift():
    rng = np.random.default_rng(3)
    rej = np.mean([rbk.ols_cusum(rng.normal(size=200))["p_value"] < 0.05 for _ in range(1500)])
    assert rej < 0.05 + 4 * np.sqrt(0.05 * 0.95 / 1500)                      # asymptotic test: conservative is fine, anti-conservative is not
    pw = np.mean([rbk.ols_cusum(np.concatenate([rng.normal(0, 1, 100), rng.normal(1.5, 1, 100)]))["p_value"] < 0.05 for _ in range(300)])
    assert pw > 0.9


# ----------------------------------------------------------------------------------------------------------------------------------------------- Page CUSUM
def test_page_cusum_equals_a_naive_loop_and_is_online():
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.normal(0, 1, 60), rng.normal(1.5, 1, 40)])
    mu0, s0, k, h = 0.1, 1.2, 0.5, 5.0
    out = rbk.page_cusum(x, mu0, s0, k, h)
    up = dn = 0.0
    alarm = None
    for t, v in enumerate(x):
        z = (v - mu0) / s0
        up, dn = max(0, up + z - k), max(0, dn - z - k)
        assert abs(out["up"][t] - up) < 1e-12 and abs(out["down"][t] - dn) < 1e-12
        if alarm is None and (up > h or dn > h):
            alarm = t
    assert out["alarm"] == alarm and out["kind"] == "online" and alarm is not None and alarm >= 60
    # causality: the statistic up to the alarm is unchanged when later data are rewritten
    y = x.copy()
    y[alarm + 1:] = 99.0
    assert np.array_equal(rbk.page_cusum(y, mu0, s0, k, h)["up"][: alarm + 1], out["up"][: alarm + 1])


def test_page_cusum_average_run_lengths_match_classical_values():
    """k = 0.5, h = 5, two-sided: in-control ARL ~ 465 and ARL ~ 10.4 for a one-sigma shift (Hawkins and Olwell's tables; Siegmund's approximation gives ~470)."""
    a0 = rbk.page_cusum_arl(0.5, 5.0, 0.0, reps=800, seed=1)
    a1 = rbk.page_cusum_arl(0.5, 5.0, 1.0, reps=800, seed=2)
    assert abs(a0["arl"] - 465) < 4 * a0["se"] + 20, a0
    assert abs(a1["arl"] - 10.4) < 4 * a1["se"] + 0.6, a1
    b = 5.0 + 1.166
    one = (np.exp(2 * 0.5 * b) - 2 * 0.5 * b - 1) / (2 * 0.25)
    assert abs(a0["arl"] - 1 / (2 / one)) < 4 * a0["se"] + 30


def test_page_cusum_validation_and_estimated_start():
    with pytest.raises(ValueError):
        rbk.page_cusum([1.0, 2.0], 0.0, 0.0)
    with pytest.raises(ValueError):
        rbk.page_cusum([1.0, np.nan], 0.0, 1.0)
    with pytest.raises(ValueError):
        rbk.page_cusum([1.0, 2.0], 0.0, 1.0, k=-1)
    x = np.concatenate([np.zeros(30), np.full(20, 3.0)])
    o = rbk.page_cusum(x, 0.0, 1.0)
    assert o["direction"] == "up" and o["estimated_change_index"] == 30


# ----------------------------------------------------------------------------------------------------------------------------------------------- Bai-Perron
def exhaustive(y, X, M, h, cost):
    n = len(y)

    def seg(a, b):
        if cost == "ssr":
            return ols_rss(y[a:b], X[a:b])
        r = ols_rss(y[a:b], X[a:b])
        return (b - a) * np.log(max(r, 1e-300) / (b - a))

    best = {}
    for m in range(0, M + 1):
        bb, bc = None, np.inf
        for cuts in itertools.combinations(range(h, n - h + 1), m):
            edges = (0,) + cuts + (n,)
            if any(edges[i + 1] - edges[i] < h for i in range(len(edges) - 1)):
                continue
            c = sum(seg(edges[i], edges[i + 1]) for i in range(len(edges) - 1))
            if c < bc - 1e-12:
                bb, bc = list(cuts), c
        best[m] = (bb, bc)
    return best


@pytest.mark.parametrize("cost,p,seed", [("ssr", 1, 0), ("ssr", 2, 1), ("gaussian", 1, 2)])
def test_dynamic_programme_equals_exhaustive_search(cost, p, seed):
    rng = np.random.default_rng(seed)
    n, h = 26, 4
    X = np.ones((n, 1)) if p == 1 else np.column_stack([np.ones(n), rng.normal(size=n)])
    y = np.concatenate([rng.normal(0, 1, 9), rng.normal(3, 1.5 if cost == "gaussian" else 1, 9), rng.normal(-1, 1, 8)])
    if p == 2:
        y = y + X[:, 1] * np.where(np.arange(n) < 13, 1.0, -2.0)
    bp = rbk.bai_perron(y, X if p > 1 else None, 3, h, cost)
    ref = exhaustive(y, X, 3, h, cost)
    for m in range(4):
        assert abs(bp.total_cost[m] - ref[m][1]) < 1e-8, (m, bp.total_cost[m], ref[m])
        assert bp.breaks[m] == ref[m][0], m
        edges = [0] + bp.breaks[m] + [n]
        assert all(b - a >= h for a, b in zip(edges[:-1], edges[1:]))


def test_bai_perron_finds_planted_breaks_and_bic_selects_the_true_number():
    rng = np.random.default_rng(5)
    y = np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 80), rng.normal(-1, 1, 120)])
    bp = rbk.bai_perron(y, None, 4, 20)
    assert bp.selected["bic"] == 2 and bp.selected["lwz"] == 2
    assert all(abs(a - b) <= 4 for a, b in zip(bp.breaks[2], [100, 180]))
    assert [round(s["coef"][0]) for s in bp.segments["bic"]] == [0, 3, -1]


def test_bai_perron_bic_formula_for_ssr_cost_matches_the_textbook_formula():
    rng = np.random.default_rng(6)
    y = np.concatenate([rng.normal(0, 1, 60), rng.normal(2, 1, 60)])
    bp = rbk.bai_perron(y, None, 2, 15)
    n = len(y)
    for m in range(3):
        k = (m + 1) * 1 + m
        assert abs(bp.criteria[m]["bic"] - (n * np.log(bp.total_cost[m] / n) + k * np.log(n))) < 1e-8
        assert abs(bp.criteria[m]["lwz"] - (np.log(bp.total_cost[m] / (n - k)) + k * 0.299 * np.log(n) ** 2.1 / n)) < 1e-8


@pytest.mark.xfail(strict=True, reason="DEFECT (low): for cost='gaussian' the BIC penalty is coded (3*(m+1)+m) log n = (4m+3) log n, but the code comment (and standard BIC) count a mean and a variance per segment plus m break dates: "
                   "2(m+1)+m = 3m+2 parameters. The per-break penalty is therefore 4 log n instead of 3 log n, which makes the Gaussian-cost selection more conservative than documented.")
def test_gaussian_cost_bic_counts_mean_variance_and_break_dates():
    rng = np.random.default_rng(7)
    y = np.concatenate([rng.normal(0, 1, 60), rng.normal(0, 3, 60)])
    bp = rbk.bai_perron(y, None, 2, 15, "gaussian")
    n = len(y)
    for m in range(3):
        k = 2 * (m + 1) + m
        assert abs(bp.criteria[m]["bic"] - (bp.total_cost[m] + k * np.log(n))) < 1e-8


def test_bai_perron_gaussian_cost_detects_a_variance_only_break_that_ssr_misses():
    rng = np.random.default_rng(8)
    y = np.concatenate([rng.normal(0, 0.5, 150), rng.normal(0, 4.0, 150)])
    g = rbk.bai_perron(y, None, 3, 30, "gaussian")
    assert g.selected["bic"] == 1 and abs(g.breaks[1][0] - 150) <= 6


def test_bai_perron_input_validation_and_minimum_segment():
    y = np.random.default_rng(9).normal(size=40)
    with pytest.raises(ValueError):
        rbk.bai_perron(y, None, 4, 10)                       # cannot fit 5 segments of >= 10
    with pytest.raises(ValueError):
        rbk.bai_perron(y, None, 2, 10, "weird")
    y2 = y.copy()
    y2[3] = np.nan
    with pytest.raises(ValueError):
        rbk.bai_perron(y2, None, 1, 10)
    with pytest.raises(ValueError):
        rbk.sup_f_test(y, None, 0.6)
    with pytest.raises(ValueError):
        rbk.chow_test(y, 0)
    with pytest.raises(ValueError):
        rbk.chow_test(y, 40)


# ----------------------------------------------------------------------------------------------------------------------------------------------- degenerate input
@pytest.mark.xfail(strict=True, reason="DEFECT (medium): a constant (zero-variance) series is reported as a highly significant structural break. sup-F divides 0/0 (floating residue) and returns inf "
                   "(reject_5pct = true via the API), OLS-CUSUM returns statistic 9.9 with p = 2e-86 because the normalised path is rounding noise, and chow_test raises ZeroDivisionError (an uncaught "
                   "non-ValueError, HTTP 500 through /breaks with tests=['chow']). The API refuses a zero-variance reference only for Page's CUSUM.")
def test_constant_series_is_not_declared_a_structural_break():
    x = np.full(100, 2.0)
    try:
        s = rbk.sup_f_test(x)
        c = rbk.ols_cusum(x)
    except ValueError:
        return                                                        # a clean refusal is acceptable
    assert np.isfinite(s["sup_f"]) and s["sup_f"] < 1.0 and c["p_value"] > 0.05


@pytest.mark.xfail(strict=True, reason="DEFECT (low): chow_test on a constant series raises ZeroDivisionError (a plain Python float division) instead of ValueError, so the API (which maps ValueError to HTTP 400) answers 500.")
def test_chow_on_constant_series_raises_value_error_not_zerodivision():
    with pytest.raises(ValueError):
        rbk.chow_test(np.full(100, 2.0), 50)


def test_perfect_step_series_does_not_blow_up_the_dynamic_programme():
    y = np.concatenate([np.zeros(50), np.ones(50)])
    bp = rbk.bai_perron(y, None, 2, 10)
    assert bp.breaks[1] == [50] and np.isfinite(list(bp.total_cost.values())).all() and bp.selected["bic"] == 1


def test_break_tests_are_retrospective_and_page_is_the_only_online_one():
    y = np.random.default_rng(0).normal(size=80)
    assert rbk.chow_test(y, 40)["kind"] == "retrospective" and rbk.sup_f_test(y)["kind"] == "retrospective" and rbk.ols_cusum(y)["kind"] == "retrospective"
    assert rbk.bai_perron(y, None, 1, 10).kind == "retrospective" and rbk.page_cusum(y, 0, 1)["kind"] == "online"
