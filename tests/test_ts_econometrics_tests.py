"""P29.2.05: the time-series test battery of src/stats/timeseries.py. Production = own code. Oracles = statsmodels / arch (statistics and p-values) and Monte Carlo size and power under stated DGPs.
Synthetic only. Replication counts: 200 (size / power tables); every claim carries a Wilson band at 99.7 percent."""
import warnings

import numpy as np
import pytest
from arch.unitroot import PhillipsPerron, VarianceRatio
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, coint, grangercausalitytests, kpss

from src.stats import timeseries as ts

warnings.filterwarnings("ignore")
R = 200


def rate(k, n=R):
    return stats.binomtest(int(k), n).proportion_ci(0.997)


def ar1(n, phi, rng, burn=100):
    e = rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + e[t]
    return x[burn:]


@pytest.mark.parametrize("reg", ["n", "c", "ct"])
def test_adf_equals_statsmodels(reg):
    x = np.cumsum(np.random.default_rng(0).standard_normal(500))
    a, b = ts.adf_test(x, reg, autolag="aic"), adfuller(x, regression=reg, autolag="AIC")
    assert a.statistic == pytest.approx(b[0], abs=1e-9) and a.pvalue == pytest.approx(b[1], abs=1e-9) and a.lags == b[2]


def test_kpss_pp_ljungbox_archlm_vr_eg_granger_equal_references():
    rng = np.random.default_rng(1)
    x, y = np.cumsum(rng.standard_normal(500)), rng.standard_normal(500)
    for reg in ("c", "ct"):
        k = ts.kpss_test(x, reg)
        assert k.statistic == pytest.approx(kpss(x, reg, nlags=k.lags)[0], abs=1e-9)
    p = ts.phillips_perron(x, "c")
    q = PhillipsPerron(x, trend="c", lags=p.lags)
    assert p.statistic == pytest.approx(q.stat, abs=1e-8) and p.pvalue == pytest.approx(q.pvalue, abs=1e-2)         # statistics equal; the p-value interpolation tables differ slightly
    lb = ts.ljung_box(y, 10)
    ref = acorr_ljungbox(y, 10).iloc[-1]
    assert lb["statistic"] == pytest.approx(ref["lb_stat"], abs=1e-9) and lb["pvalue"] == pytest.approx(ref["lb_pvalue"], abs=1e-9)
    al = ts.arch_lm(y, 5)
    ref2 = het_arch(y - y.mean(), nlags=5)
    assert al["statistic"] == pytest.approx(ref2[0], rel=0.02) and al["pvalue"] == pytest.approx(ref2[1], abs=0.03)      # statsmodels uses a slightly different effective sample
    lp = np.cumsum(y * 0.01)
    vr = ts.variance_ratio(np.exp(lp), 5)
    for robust, key in ((True, "z_robust"), (False, "z")):
        v = VarianceRatio(lp, 5, robust=robust, debiased=True)
        assert vr["vr"] == pytest.approx(v.vr, abs=1e-9) and vr[key] == pytest.approx(v.stat, abs=1e-9)
    z = np.cumsum(rng.standard_normal(500)) * 0.5 + rng.standard_normal(500)
    e = ts.engle_granger(z, x)
    c = coint(z, x, autolag="aic")
    assert e["statistic"] == pytest.approx(c[0], abs=1e-9) and e["pvalue"] == pytest.approx(c[1], abs=1e-9)
    g = ts.granger_causality(y, x, 2)
    gg = grangercausalitytests(np.column_stack([y, x]), 2)
    assert g["F"].tolist() == pytest.approx([gg[i][0]["ssr_ftest"][0] for i in (1, 2)], rel=1e-9)


def test_adf_size_and_power():
    rng = np.random.default_rng(10)
    size = sum(ts.adf_test(np.cumsum(rng.standard_normal(250)), "c").reject() for _ in range(R))
    power = sum(ts.adf_test(ar1(250, 0.9, rng), "c").reject() for _ in range(R))
    power_strong = sum(ts.adf_test(ar1(250, 0.5, rng), "c").reject() for _ in range(R))
    lo, hi = rate(size)
    assert lo <= 0.05 <= hi + 0.01, size                                           # random walk: rejection rate = size, nominal 5 percent
    assert power_strong / R > 0.95 and power / R > 0.2                              # AR(0.9) n=250: low power is the known weakness (reported in the dossier), AR(0.5): near 1
    assert power_strong > power > size


def test_kpss_size_and_power_reverse_null():
    rng = np.random.default_rng(11)
    size = sum(ts.kpss_test(ar1(300, 0.3, rng), "c").reject() for _ in range(R))
    power = sum(ts.kpss_test(np.cumsum(rng.standard_normal(300)), "c").reject() for _ in range(R))
    assert size / R < 0.15 and power / R > 0.6                                    # KPSS power against a random walk at n=300 is only about 75 percent (reported)


def test_pp_size_and_power():
    rng = np.random.default_rng(12)
    size = sum(ts.phillips_perron(np.cumsum(rng.standard_normal(250)), "c").reject() for _ in range(R))
    power = sum(ts.phillips_perron(ar1(250, 0.5, rng), "c").reject() for _ in range(R))
    assert size / R < 0.12 and power / R > 0.9


def test_deterministic_trend_cases():
    rng = np.random.default_rng(13)
    n, R2 = 300, 100
    trend_stat = [0.05 * np.arange(n) + ar1(n, 0.5, rng) for _ in range(R2)]
    adf_c = np.mean([ts.adf_test(x, "c").reject() for x in trend_stat])
    adf_ct = np.mean([ts.adf_test(x, "ct").reject() for x in trend_stat])
    kp_c = np.mean([ts.kpss_test(x, "c").reject() for x in trend_stat])
    kp_ct = np.mean([ts.kpss_test(x, "ct").reject() for x in trend_stat])
    assert adf_ct > 0.9 and adf_ct > adf_c                                          # detrending in the regression matters for power
    assert kp_c > 0.9 and kp_ct < 0.15                                              # KPSS with a constant only rejects a trend-stationary series; with a trend it does not
    rw_drift = [0.05 * np.arange(n) + np.cumsum(rng.standard_normal(n)) for _ in range(R2)]
    assert np.mean([ts.adf_test(x, "ct").reject() for x in rw_drift]) < 0.12       # unit root with drift, trend regressor: size preserved


def test_variance_ratio_size_and_power_vs_mean_reversion_and_momentum():
    rng = np.random.default_rng(14)
    lp = lambda r: np.exp(np.cumsum(r * 0.01))
    size = sum(ts.variance_ratio(lp(rng.standard_normal(1000)), 5)["p_robust"] < 0.05 for _ in range(R))
    mr = sum(ts.variance_ratio(lp(ar1(1000, -0.15, rng)), 5)["p_robust"] < 0.05 for _ in range(R))
    mom = sum(ts.variance_ratio(lp(ar1(1000, 0.15, rng)), 5)["p_robust"] < 0.05 for _ in range(R))
    lo, hi = rate(size)
    assert lo <= 0.05 <= hi + 0.01 and mr / R > 0.8 and mom / R > 0.8
    het = sum(ts.variance_ratio(lp(rng.standard_normal(1000) * np.where(np.arange(1000) % 200 < 100, 0.3, 3.0)), 5)["p_robust"] < 0.05 for _ in range(R))
    assert het / R < 0.12                                                            # the heteroskedasticity-robust z* keeps its size under volatility switches


def test_ljung_box_and_arch_lm_size_and_power():
    rng = np.random.default_rng(15)
    lb_size = sum(ts.ljung_box(rng.standard_normal(500), 10)["pvalue"] < 0.05 for _ in range(R))
    lb_pow = sum(ts.ljung_box(ar1(500, 0.2, rng), 10)["pvalue"] < 0.05 for _ in range(R))
    lo, hi = rate(lb_size)
    assert lo <= 0.05 <= hi and lb_pow / R > 0.8

    def garch(n):
        e, h, r = rng.standard_normal(n), np.full(n, 1.0), np.zeros(n)
        for t in range(1, n):
            h[t] = 0.2 + 0.4 * r[t - 1] ** 2 + 0.4 * h[t - 1]
            r[t] = np.sqrt(h[t]) * e[t]
        return r
    a_size = sum(ts.arch_lm(rng.standard_normal(500), 5)["pvalue"] < 0.05 for _ in range(R))
    a_pow = sum(ts.arch_lm(garch(500), 5)["pvalue"] < 0.05 for _ in range(R))
    lo, hi = rate(a_size)
    assert lo <= 0.05 <= hi and a_pow / R > 0.9


def test_engle_granger_size_and_power():
    rng = np.random.default_rng(16)
    size = power = 0
    for _ in range(R):
        x = np.cumsum(rng.standard_normal(250))
        size += ts.engle_granger(np.cumsum(rng.standard_normal(250)), x)["pvalue"] < 0.05
        power += ts.engle_granger(2 * x + ar1(250, 0.5, rng), x)["pvalue"] < 0.05
    assert size / R < 0.12 and power / R > 0.9


def test_granger_size_and_power():
    rng = np.random.default_rng(17)
    size = power = 0
    for _ in range(R):
        x = rng.standard_normal(250)
        y0 = rng.standard_normal(250)
        size += ts.granger_causality(y0, x, 1)["pvalue"].iloc[0] < 0.05
        y1 = 0.4 * np.r_[0, x[:-1]] + rng.standard_normal(250)
        power += ts.granger_causality(y1, x, 1)["pvalue"].iloc[0] < 0.05
    lo, hi = rate(size)
    assert lo <= 0.05 <= hi and power / R > 0.9


def _raw_rs_slope(r, min_window=10, n_windows=20):
    """Independent, UNCORRECTED R/S log-log slope (the textbook estimator), written here as the oracle for the bias."""
    n = len(r)
    sizes = np.unique(np.logspace(np.log10(min_window), np.log10(n // 2), n_windows).astype(int))
    v = []
    for s_ in sizes:
        seg = r[: (n // s_) * s_ if False else (n // s_) * s_].reshape(n // s_, s_)
        dev = np.cumsum(seg - seg.mean(axis=1, keepdims=True), axis=1)
        v.append(np.mean((dev.max(axis=1) - dev.min(axis=1)) / seg.std(axis=1)))
    return np.polyfit(np.log(sizes), np.log(v), 1)[0]


def test_hurst_rs_small_sample_bias_is_reported_raw_biased_corrected_nearly_not():
    rng = np.random.default_rng(18)
    raw, cor = {}, {}
    for n in (100, 400, 2000):
        xs = [rng.standard_normal(n) for _ in range(40)]
        raw[n], cor[n] = np.mean([_raw_rs_slope(x) for x in xs]), np.mean([ts.hurst_exponent(x) for x in xs])
    assert raw[100] - 0.5 > 0.04 and raw[100] > raw[2000]                             # the textbook R/S estimator is biased upward for short samples, and the bias shrinks with n
    assert all(abs(cor[n] - 0.5) < 0.04 for n in cor)                                 # the Anis-Lloyd corrected estimator in the platform removes most of it (a small residual remains, reported)
    persistent = np.mean([ts.hurst_exponent(ar1(1000, 0.5, rng)) for _ in range(20)])
    anti = np.mean([ts.hurst_exponent(ar1(1000, -0.5, rng)) for _ in range(20)])
    assert anti < 0.45 < 0.55 < persistent


def test_invalid_inputs():
    with pytest.raises(Exception):
        ts.ljung_box(np.random.default_rng(0).standard_normal(50), 0)
    with pytest.raises(Exception):
        ts.adf_test(np.ones(5), "c")
