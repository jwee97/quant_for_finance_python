"""Independent verification of conformal prediction (S10.0.10, S10.0.11, S10.0.12): src/distributional/conformal.py and the existing src/ml/calibration.py."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.distributional import conformal as cf
from src.distributional import scoring as sc
from src.distributional.predictive import Normal
from src.ml import calibration as cal


def wilson(k, n, z=2.5758):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ------------------------------------------------------------------------------------------------------------ the conformal quantile
def test_conformal_quantile_is_the_ceil_n_plus_1_order_statistic():
    rng = np.random.default_rng(1)
    for n in (10, 19, 20, 99, 100):
        s = rng.random(n)
        for a in (0.05, 0.1, 0.5):
            k = math.ceil((n + 1) * (1 - a))
            ref = float("inf") if k > n else np.sort(s)[k - 1]
            assert cf.conformal_quantile(s, a) == ref
    assert cf.conformal_quantile([], 0.1) == float("inf")


def test_weighted_conformal_quantile_with_equal_weights_equals_unweighted():
    rng = np.random.default_rng(2)
    for n in (19, 50, 120):
        s = rng.random(n)
        assert cf.conformal_quantile(s, 0.1, np.ones(n)) == cf.conformal_quantile(s, 0.1)


def test_weighted_conformal_quantile_matches_independent_barber_definition():
    rng = np.random.default_rng(3)
    n, a, rho = 80, 0.1, 0.97
    s = rng.random(n)
    w = rho ** np.arange(n - 1, -1, -1)                       # newest weight 1
    # Barber et al. (2023): Q_{1-a}( sum_i w_i/(sum w + 1) delta_{s_i} + 1/(sum w + 1) delta_{+inf} )
    p = w / (w.sum() + 1.0)
    order = np.argsort(s)
    cum = np.cumsum(p[order])
    k = np.searchsorted(cum, 1 - a, side="left")
    ref = float("inf") if k >= n else s[order][k]
    assert cf.conformal_quantile(s, a, w) == ref


# ------------------------------------------------------------------------------------------------------------ finite-sample coverage
@pytest.mark.parametrize("score", ["abs", "scaled", "cqr"])
@pytest.mark.parametrize("n", [29, 99])
def test_split_conformal_exact_finite_sample_coverage_on_exchangeable_data(score, n):
    rng = np.random.default_rng(10 + n)
    alpha = 0.1
    target = math.ceil((n + 1) * (1 - alpha)) / (n + 1)
    reps, hits, tot = 3000, 0, 0
    for _ in range(reps):
        # heteroskedastic exchangeable (iid) world: y = 2 x + s(x) e
        xc, xt = rng.standard_normal(n), rng.standard_normal(2)
        sc_c, sc_t = np.exp(0.5 * xc), np.exp(0.5 * xt)
        yc, yt = 2 * xc + sc_c * rng.standard_normal(n), 2 * xt + sc_t * rng.standard_normal(2)
        if score == "abs":
            r = cf.split_conformal(2 * xc, yc, 2 * xt, alpha)
        elif score == "scaled":
            r = cf.split_conformal(2 * xc, yc, 2 * xt, alpha, "scaled", scale_cal=sc_c, scale_test=sc_t)
        else:
            z = stats.norm.ppf(0.95)
            r = cf.split_conformal(None, yc, None, alpha, "cqr", lo_cal=2 * xc - z * sc_c, hi_cal=2 * xc + z * sc_c, lo_test=2 * xt - z * sc_t, hi_test=2 * xt + z * sc_t)
        hits += int(((yt >= r["lower"]) & (yt <= r["upper"])).sum())
        tot += 2
    lo, hi = wilson(hits, tot)
    assert lo <= target <= hi, (score, n, hits / tot, target)


def test_split_conformal_cqr_repairs_overconfident_quantile_forecast():
    rng = np.random.default_rng(11)
    n = 2000
    yc, yt = rng.standard_normal(n), rng.standard_normal(5000)
    r = cf.split_conformal(None, yc, None, 0.1, "cqr", lo_cal=np.full(n, -0.5), hi_cal=np.full(n, 0.5), lo_test=np.full(5000, -0.5), hi_test=np.full(5000, 0.5))
    cov = np.mean((yt >= r["lower"]) & (yt <= r["upper"]))
    assert abs(cov - 0.9) < 0.02 and r["q"] > 0


def test_split_conformal_refuses_garbage():
    with pytest.raises(ValueError):
        cf.split_conformal(np.zeros(30), np.zeros(30), np.zeros(5), 0.1, "mystery")
    with pytest.raises(ValueError):
        cf.split_conformal(np.zeros(30), np.zeros(30), np.zeros(5), 1.5)
    with pytest.raises(ValueError):
        cf.split_conformal(np.zeros(30), np.zeros(30), np.zeros(5), 0.1, "scaled", scale_cal=np.zeros(30), scale_test=np.ones(5))


# ------------------------------------------------------------------------------------------------------------ ACI bound on adversarial sequences, both implementations
def _bound(a1, gamma, T):
    return (max(a1, 1 - a1) + gamma) / (gamma * T)


def adversarial(kind, n, rng):
    if kind == "iid":
        return rng.standard_normal(n)
    if kind == "alternating":
        return np.where(np.arange(n) % 2 == 0, 1e-6, 1e6) * rng.standard_normal(n)
    if kind == "exploding":
        return np.exp(np.arange(n) / 300.0) * rng.standard_normal(n)
    if kind == "shrinking":
        return np.exp(-np.arange(n) / 300.0) * rng.standard_normal(n)
    if kind == "always_outlier":        # each new point is far bigger than anything seen: the interval always misses unless it is the whole line
        return np.cumprod(np.full(n, 1.05)) * np.sign(rng.standard_normal(n))
    if kind == "blocks":
        return np.repeat([1.0, 100.0, 0.01, 10.0], n // 4) * rng.standard_normal(n // 4 * 4)
    raise AssertionError


@pytest.mark.parametrize("kind", ["iid", "alternating", "exploding", "shrinking", "always_outlier", "blocks"])
@pytest.mark.parametrize("gamma", [0.002, 0.01, 0.05])
def test_new_aci_bound_holds_on_adversarial_sequences(kind, gamma):
    rng = np.random.default_rng(20)
    n = 2000
    y = adversarial(kind, n, rng)
    r = cf.online_conformal(y, np.zeros(len(y)), 0.1, "aci", gamma=gamma, window=100, min_calibration=20)
    err = r["miss"][~np.isnan(r["miss"])]
    assert abs(err.mean() - 0.1) <= _bound(0.1, gamma, len(err)) + 1e-12
    assert r["aci_bound_met"]


@pytest.mark.parametrize("kind", ["iid", "alternating", "exploding", "always_outlier", "blocks"])
def test_existing_ml_aci_bound_holds_on_adversarial_sequences(kind):
    rng = np.random.default_rng(21)
    n = 2000
    y = pd.Series(adversarial(kind, n, rng))
    pred = pd.Series(np.zeros(len(y)))
    r = cal.adaptive_conformal(pred, y, alpha=0.1, gamma=0.01, window=100, min_calibration=20)
    assert abs(r["average_miscoverage"] - 0.1) <= r["bound"] + 1e-12


@pytest.mark.xfail(strict=True, reason="DEFECT (low-medium, PRE-EXISTING code the workstream claims was 'checked unchanged'): ml.calibration.adaptive_conformal returns the point interval pred +- 0 when alpha_t >= 1 (its docstring says EMPTY); "
                   "with zero residuals it never misses, alpha_t grows without bound and the average miscoverage is 0.0 against alpha = 0.1 and a stated bound of 0.031 at T = 3000: the 'for any sequence' guarantee is false. "
                   "The new conformal.online_conformal uses the empty set and respects the bound.")
def test_existing_ml_aci_perfect_forecast_violates_the_documented_any_sequence_bound():
    """ml.calibration.adaptive_conformal: the docstring says the interval is EMPTY when alpha_t >= 1, but the code uses q = 0 (a point interval pred +- 0).
    For y == pred exactly (zero residuals) the point interval never misses, alpha_t grows without limit and the average miscoverage is 0, which is 0.1 away from alpha: the stated
    guarantee 'for any sequence of outcomes' fails once (max(a1, 1-a1)+gamma)/(gamma T) < alpha."""
    n = 3000
    pred = pd.Series(np.zeros(n))
    y = pd.Series(np.zeros(n))
    r = cal.adaptive_conformal(pred, y, alpha=0.1, gamma=0.01, window=100, min_calibration=20)
    assert abs(r["average_miscoverage"] - 0.1) <= r["bound"] + 1e-12


def test_new_aci_perfect_forecast_respects_the_bound_because_the_empty_set_is_used():
    n = 3000
    r = cf.online_conformal(np.zeros(n), np.zeros(n), 0.1, "aci", gamma=0.01, window=100, min_calibration=20)
    err = r["miss"][~np.isnan(r["miss"])]
    assert abs(err.mean() - 0.1) <= _bound(0.1, 0.01, len(err)) + 1e-12


# ------------------------------------------------------------------------------------------------------------ point-in-time of conformal with a delay
@pytest.mark.parametrize("method", ["split", "weighted"])
def test_intervals_use_only_outcomes_older_than_the_delay(method):
    rng = np.random.default_rng(30)
    n, delay = 400, 5
    y = rng.standard_normal(n)
    base = cf.online_conformal(y, np.zeros(n), 0.1, method, window=100, min_calibration=20, delay=delay)
    t0 = 300
    y2 = y.copy()
    y2[t0 - delay + 1: t0 + 1] += 50.0                         # outcomes younger than `delay` at time t0 (indices t0-delay+1 .. t0)
    chg = cf.online_conformal(y2, np.zeros(n), 0.1, method, window=100, min_calibration=20, delay=delay)
    assert base["lower"][t0] == chg["lower"][t0] and base["upper"][t0] == chg["upper"][t0]


@pytest.mark.xfail(strict=True, reason="DEFECT (medium, point-in-time): with delay > 1 the ACI level alpha_t is updated with the miss indicator of the INTERVAL OF THE PREVIOUS ROW err[t-1] "
                   "(a_t = a_t + gamma (alpha - err[t])) immediately, although the outcome of row t-1 is not known at row t when the outcomes are delay > 1 periods old (multi-step forecasts). "
                   "The interval at row t therefore depends on y[t-1], y[t-2], ..., y[t-delay+1], which the same function refuses to use for the calibration scores. "
                   "Same behaviour in ml.calibration.adaptive_conformal. Only delay = 1 (one-step) is point-in-time for ACI.")
def test_aci_with_delay_uses_no_outcome_younger_than_the_delay():
    rng = np.random.default_rng(31)
    n, delay = 400, 5
    y = rng.standard_normal(n)
    base = cf.online_conformal(y, np.zeros(n), 0.1, "aci", gamma=0.05, window=100, min_calibration=20, delay=delay)
    t0 = 300
    y2 = y.copy()
    y2[t0 - delay + 1: t0] += 50.0                             # younger than delay at t0 and strictly before t0
    chg = cf.online_conformal(y2, np.zeros(n), 0.1, "aci", gamma=0.05, window=100, min_calibration=20, delay=delay)
    assert base["lower"][t0] == chg["lower"][t0] and base["upper"][t0] == chg["upper"][t0]


def test_aci_with_delay_one_is_point_in_time():
    rng = np.random.default_rng(32)
    n = 400
    y = rng.standard_normal(n)
    base = cf.online_conformal(y, np.zeros(n), 0.1, "aci", gamma=0.05, window=100, min_calibration=20)
    y2 = y.copy()
    y2[300:] += 50.0
    chg = cf.online_conformal(y2, np.zeros(n), 0.1, "aci", gamma=0.05, window=100, min_calibration=20)
    assert np.array_equal(base["lower"][:301], chg["lower"][:301], equal_nan=True) and np.array_equal(base["upper"][:301], chg["upper"][:301], equal_nan=True)


def test_existing_rolling_split_conformal_delay_rule_and_unchanged_contract():
    rng = np.random.default_rng(33)
    n, delay = 300, 4
    y = pd.Series(rng.standard_normal(n))
    p = pd.Series(np.zeros(n))
    a = cal.rolling_split_conformal(p, y, window=100, min_calibration=20, delay=delay)
    y2 = y.copy()
    y2.iloc[250 - delay + 1:251] += 40
    b = cal.rolling_split_conformal(p, y2, window=100, min_calibration=20, delay=delay)
    assert a["lower"].iloc[250] == b["lower"].iloc[250]


# ------------------------------------------------------------------------------------------------------------ variance shift claim
def test_variance_shift_aci_beats_rolling_split_in_the_first_50_days_averaged_over_seeds():
    """Implementer's claim (one seed): first 50 days after a 3x variance shift, misses split 68%, weighted 50%, ACI 46%. Reproduce over 30 seeds."""
    res = {"split": [], "weighted": [], "aci": []}
    for s in range(30):
        rng = np.random.default_rng(1000 + s)
        y = np.where(np.arange(4000) < 2000, 1.0, 3.0) * rng.standard_normal(4000)
        for m, kw in (("split", {}), ("weighted", {"decay": 0.99}), ("aci", {"gamma": 0.005})):
            r = cf.online_conformal(y, np.zeros(4000), 0.1, m, window=500, **kw)
            res[m].append(np.nanmean(r["miss"][2000:2050]))
    mean = {k: float(np.mean(v)) for k, v in res.items()}
    print("first-50-day miss rates (30 seeds):", mean)
    assert mean["aci"] < mean["split"] and mean["weighted"] < mean["split"]
    assert mean["split"] > 0.55           # rolling split is badly miscalibrated right after the shift
    assert mean["aci"] < 0.60


def test_coverage_of_all_methods_on_stationary_iid_data_is_nominal():
    rng = np.random.default_rng(40)
    y = rng.standard_normal(6000)
    for m in ("split", "weighted", "aci"):
        r = cf.online_conformal(y, np.zeros(6000), 0.1, m, window=500)
        assert abs(r["coverage"] - 0.9) < 0.02, (m, r["coverage"])


# ------------------------------------------------------------------------------------------------------------ PIT recalibration
def test_pit_recalibrator_repairs_overdispersed_forecast_and_does_not_peek():
    rng = np.random.default_rng(50)
    n = 4000
    y = rng.standard_normal(n)
    f = Normal(np.zeros(n), np.full(n, 1.8))                  # too wide
    pit = f.pit(y)
    rec = cf.PITRecalibrator().fit(pit[:2000])
    p2 = rec.pit(f.subset(np.arange(2000, n)), y[2000:])
    assert stats.kstest(p2, "uniform").pvalue > 0.001
    lo, hi = rec.quantile(f.subset(np.arange(2000, n)), [0.05, 0.95])[:, 0], rec.quantile(f.subset(np.arange(2000, n)), [0.05, 0.95])[:, 1]
    cov = np.mean((y[2000:] >= lo) & (y[2000:] <= hi))
    assert abs(cov - 0.9) < 0.03
    # raw forecast over-covers
    lo0, hi0 = f.interval(0.9)
    assert np.mean((y >= lo0) & (y <= hi0)) > 0.97


def test_calibrate_intervals_widens_narrow_intervals_to_nominal_out_of_sample():
    rng = np.random.default_rng(51)
    n = 3000
    y = rng.standard_normal(n)
    r = cf.calibrate_intervals(y, np.full(n, -1.0), np.full(n, 1.0), 0.9)        # +-1 covers 68%
    assert r["stretch"] > 1.3
    assert abs(r["after"]["coverage"] - 0.9) < 0.03 and r["before"]["coverage"] < 0.75
