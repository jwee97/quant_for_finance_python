"""Independent verification (Wave 4e) of P29.2.05: the time-series test battery in ``stats.timeseries``. Statistics re-derived from the primary formulas (Dickey-Fuller regressions, Phillips-Perron
1988 corrections, KPSS 1992, Ljung-Box, Engle LM, Lo-MacKinlay) with fresh code; critical values re-derived by our own Monte Carlo of the null distributions (not read from the tables the production code
uses); size / power measured with Monte Carlo standard errors. statsmodels / arch only cross-check, and every convention difference is asserted or named. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.tsa.adfvalues import mackinnonp

from src.stats import timeseries as ts


# ------------------------------------------------------------------------------------------------------------------ fresh oracles
def ar1(n, phi, rng, burn=100):
    e = rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + e[t]
    return x[burn:]


def adf_stat_fresh(y, p, reg, start=None):
    """t statistic on y_{t-1} in  dy_t = g y_{t-1} + sum_{i<=p} d_i dy_{t-i} + [c] + [b t] + [q t^2] + e_t, sample t = start+1..n (start defaults to p)."""
    y = np.asarray(y, float)
    dy = np.diff(y)
    s = p if start is None else start
    dep = dy[s:]
    n = len(dep)
    cols = [y[s: len(y) - 1]] + [dy[s - i: len(dy) - i] for i in range(1, p + 1)]
    t = np.arange(1, n + 1.0)
    if reg in ("c", "ct", "ctt"):
        cols.append(np.ones(n))
    if reg in ("ct", "ctt"):
        cols.append(t)
    if reg == "ctt":
        cols.append(t * t)
    X = np.column_stack(cols)
    b = np.linalg.solve(X.T @ X, X.T @ dep)
    u = dep - X @ b
    s2 = u @ u / (n - X.shape[1])
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
    return b[0] / se, n, float(u @ u), X.shape[1]


def pp_fresh(y, reg, lags):
    y = np.asarray(y, float)
    n = len(y) - 1
    X = np.column_stack([y[:-1]] + ([np.ones(n)] if reg != "n" else []) + ([np.arange(1, n + 1.0)] if reg == "ct" else []))
    b = np.linalg.solve(X.T @ X, X.T @ y[1:])
    u = y[1:] - X @ b
    k = X.shape[1]
    s2 = u @ u / (n - k)
    g0 = u @ u / n
    lam = g0 + 2 * sum((1 - j / (lags + 1)) * (u[j:] @ u[:-j]) / n for j in range(1, lags + 1))
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
    t = (b[0] - 1) / se
    return np.sqrt(g0 / lam) * t - 0.5 * (lam - g0) / np.sqrt(lam) * (n * se / np.sqrt(s2))


def kpss_fresh(y, reg, lags):
    y = np.asarray(y, float)
    n = len(y)
    Z = np.ones((n, 1)) if reg == "c" else np.column_stack([np.ones(n), np.arange(1, n + 1.0)])
    u = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    lrv = u @ u / n + 2 * sum((1 - j / (lags + 1)) * (u[j:] @ u[:-j]) / n for j in range(1, lags + 1))
    return float(np.cumsum(u) @ np.cumsum(u) / (n * n * lrv))


def ratio(k, n):
    p = k / n
    return p, np.sqrt(max(p * (1 - p), 1e-12) / n)


# --------------------------------------------------------------------------------------------------------------------------- ADF
@pytest.mark.parametrize("reg", ["n", "c", "ct", "ctt"])
@pytest.mark.parametrize("p", [0, 2, 5])
def test_adf_statistic_equals_fresh_regression_for_every_deterministic_case(reg, p):
    rng = np.random.default_rng(10 + p)
    y = np.cumsum(rng.standard_normal(300)) + (0.02 * np.arange(300) if reg in ("ct", "ctt") else 0.0)
    r = ts.adf_test(y, reg, maxlag=p, autolag=None)
    st, nobs, *_ = adf_stat_fresh(y, p, reg)
    assert r.statistic == pytest.approx(st, abs=1e-9) and r.nobs == nobs and r.lags == p and r.regression == reg
    assert r.pvalue == pytest.approx(float(mackinnonp(st, regression=reg, N=1)), abs=1e-8)


def test_adf_aic_lag_selection_equals_fresh_selection_on_the_common_sample():
    rng = np.random.default_rng(20)
    y = np.cumsum(ar1(400, 0.4, rng))
    maxlag = 8
    scores = {}
    for p in range(maxlag + 1):
        _, n, rss, k = adf_stat_fresh(y, p, "c", start=maxlag)                 # every candidate on the same sample
        scores[p] = n * np.log(rss / n) + 2 * k
    r = ts.adf_test(y, "c", maxlag=maxlag, autolag="aic")
    assert r.lags == min(scores, key=scores.get)
    st, nobs, *_ = adf_stat_fresh(y, r.lags, "c")                              # the statistic is re-computed on the full sample at the chosen lag
    assert r.statistic == pytest.approx(st, abs=1e-9) and r.nobs == nobs


def _df_null_stats(n, reg, R, seed):
    """t-statistics of the lag-free DF regression under a driftless random walk, vectorised (independent Monte Carlo)."""
    rng = np.random.default_rng(seed)
    out = np.empty(R)
    for b0 in range(0, R, 2000):
        m = min(2000, R - b0)
        y = np.cumsum(rng.standard_normal((m, n)), axis=1)
        yl, dep = y[:, :-1], np.diff(y, axis=1)
        nn = n - 1
        cols = [yl]
        if reg in ("c", "ct"):
            cols.append(np.ones((m, nn)))
        if reg == "ct":
            cols.append(np.broadcast_to(np.arange(1, nn + 1.0), (m, nn)))
        X = np.stack(cols, axis=2)
        XtX = np.einsum("mti,mtj->mij", X, X)
        Xty = np.einsum("mti,mt->mi", X, dep)
        beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
        u = dep - np.einsum("mti,mi->mt", X, beta)
        s2 = (u ** 2).sum(axis=1) / (nn - X.shape[2])
        inv00 = np.linalg.inv(XtX)[:, 0, 0]
        out[b0: b0 + m] = beta[:, 0] / np.sqrt(s2 * inv00)
    return out


@pytest.mark.parametrize("reg", ["n", "c", "ct"])
def test_adf_critical_values_and_pvalues_match_an_independent_null_simulation(reg):
    n = 250
    sim = _df_null_stats(n, reg, 24000, 100 + len(reg))
    r0 = ts.adf_test(np.cumsum(np.random.default_rng(1).standard_normal(n)), reg, maxlag=0, autolag=None)
    for lvl, q in (("1%", 0.01), ("5%", 0.05), ("10%", 0.10)):
        emp = np.quantile(sim, q)
        se = np.sqrt(q * (1 - q) / len(sim)) / stats.gaussian_kde(sim)(emp)[0]
        assert abs(r0.critical_values[lvl] - emp) < 4 * se + 0.03, (reg, lvl, r0.critical_values[lvl], emp)
    # p-value calibration: the fraction of simulated statistics below the 5 percent quantile of production's own p-value map is 0.05 +- MC error
    p_sim = np.array([float(mackinnonp(s, regression=reg, N=1)) for s in sim[:4000]])
    assert abs((p_sim < 0.05).mean() - 0.05) < 0.012 and abs((p_sim < 0.10).mean() - 0.10) < 0.016


def test_adf_matches_statsmodels_cross_check():
    from statsmodels.tsa.stattools import adfuller
    rng = np.random.default_rng(30)
    y = np.cumsum(rng.standard_normal(300))
    for reg in ("c", "ct"):
        a = ts.adf_test(y, reg, autolag="aic")
        sm_ = adfuller(y, regression=reg, autolag="AIC")
        assert a.statistic == pytest.approx(sm_[0], abs=1e-8) and a.pvalue == pytest.approx(sm_[1], abs=1e-8) and a.lags == sm_[2]


# ----------------------------------------------------------------------------------------------------------------- Phillips-Perron, KPSS
@pytest.mark.parametrize("reg", ["n", "c", "ct"])
@pytest.mark.parametrize("lags", [0, 4, 12])
def test_phillips_perron_tau_equals_fresh_formula(reg, lags):
    rng = np.random.default_rng(40 + lags)
    y = np.cumsum(ar1(300, 0.3, rng))
    r = ts.phillips_perron(y, reg, lags=lags)
    assert r.statistic == pytest.approx(pp_fresh(y, reg, lags), abs=1e-9) and r.lags == lags and r.nobs == len(y) - 1


def test_phillips_perron_cross_check_with_arch_names_the_convention():
    arch = pytest.importorskip("arch.unitroot")
    rng = np.random.default_rng(41)
    y = np.cumsum(rng.standard_normal(400))
    mine = ts.phillips_perron(y, "c", lags=12)
    a = arch.PhillipsPerron(y, lags=12, trend="c", test_type="tau")
    assert mine.statistic == pytest.approx(a.stat, abs=0.05)                  # same estimator up to the sample-size convention (n vs n-1) in the long-run variance
    assert abs(mine.pvalue - a.pvalue) < 0.02


@pytest.mark.parametrize("reg", ["c", "ct"])
@pytest.mark.parametrize("lags", [0, 6])
def test_kpss_statistic_equals_fresh_formula_and_statsmodels_legacy_lags(reg, lags):
    rng = np.random.default_rng(50)
    y = ar1(300, 0.5, rng) + (0.02 * np.arange(300) if reg == "ct" else 0)
    k = ts.kpss_test(y, reg, lags=lags)
    assert k.statistic == pytest.approx(kpss_fresh(y, reg, lags), abs=1e-10)
    from statsmodels.tsa.stattools import kpss
    sm_stat = kpss(y, regression=reg, nlags=lags)[0]
    assert k.statistic == pytest.approx(sm_stat, abs=1e-9)
    d = ts.kpss_test(y, reg)                                                    # default bandwidth = the 'legacy' rule int(ceil(12 (n/100)^0.25)); statsmodels' default is 'auto' (Hobijn et al.)
    assert d.lags == int(np.ceil(12 * (300 / 100) ** 0.25))


@pytest.mark.parametrize("reg,key", [("c", "5%"), ("ct", "5%"), ("c", "1%"), ("c", "10%")])
def test_kpss_critical_values_match_independent_simulation(reg, key):
    rng = np.random.default_rng(60)
    n, R = 1200, 6000
    stat = np.empty(R)
    for i in range(R):
        stat[i] = kpss_fresh(rng.standard_normal(n), reg, 0)                    # iid errors: the long-run variance is the variance, so the asymptotic law is the Cramer-von Mises functional
    q = 1 - float(key.strip("%")) / 100
    emp = np.quantile(stat, q)
    crit = ts.kpss_test(rng.standard_normal(n), reg, lags=0).critical_values[key]
    se = np.sqrt(q * (1 - q) / R) / stats.gaussian_kde(stat)(emp)[0]
    assert abs(crit - emp) < 4 * se + 0.01, (reg, key, crit, emp)


# ------------------------------------------------------------------------------------------------------------------ size and power
def test_size_and_power_of_unit_root_and_stationarity_tests_with_mc_standard_errors():
    R, n = 400, 250
    rng = np.random.default_rng(70)
    cnt = {k: 0 for k in ("adf_size", "pp_size", "adf_pow09", "pp_pow05", "kpss_size_ar03", "kpss_pow_rw", "adf_ct_size", "adf_ct_pow", "kpss_ct_size", "kpss_c_trend_overreject")}
    for _ in range(R):
        rw = np.cumsum(rng.standard_normal(n))
        cnt["adf_size"] += ts.adf_test(rw, "c").pvalue < 0.05
        cnt["pp_size"] += ts.phillips_perron(rw, "c").pvalue < 0.05
        cnt["adf_pow09"] += ts.adf_test(ar1(n, 0.9, rng), "c").pvalue < 0.05
        cnt["pp_pow05"] += ts.phillips_perron(ar1(n, 0.5, rng), "c").pvalue < 0.05
        cnt["kpss_size_ar03"] += ts.kpss_test(ar1(n, 0.3, rng), "c").pvalue < 0.05
        cnt["kpss_pow_rw"] += ts.kpss_test(rw, "c").pvalue < 0.05
        drift = np.cumsum(0.2 + rng.standard_normal(n))
        cnt["adf_ct_size"] += ts.adf_test(drift, "ct").pvalue < 0.05
        tsr = 0.05 * np.arange(n) + ar1(n, 0.5, rng)
        cnt["adf_ct_pow"] += ts.adf_test(tsr, "ct").pvalue < 0.05
        cnt["kpss_ct_size"] += ts.kpss_test(tsr, "ct").pvalue < 0.05
        cnt["kpss_c_trend_overreject"] += ts.kpss_test(tsr, "c").pvalue < 0.05
    p = {k: ratio(v, R) for k, v in cnt.items()}
    for k in ("adf_size", "pp_size", "adf_ct_size"):
        assert abs(p[k][0] - 0.05) < 4 * p[k][1] + 0.03, (k, p[k])
    assert p["kpss_size_ar03"][0] < 0.05 + 4 * p["kpss_size_ar03"][1]            # conservative at most
    assert p["kpss_ct_size"][0] < 0.08
    assert p["adf_pow09"][0] > 0.6 and p["pp_pow05"][0] > 0.95 and p["adf_ct_pow"][0] > 0.9
    assert p["kpss_pow_rw"][0] > 0.6                                             # power of KPSS against a random walk at n=250 is moderate with the long default bandwidth
    assert p["kpss_c_trend_overreject"][0] > 0.9                                 # deterministic-trend case: omitting the trend makes KPSS reject trend-stationarity, as theory says


def test_ljung_box_matches_fresh_formula_degrees_of_freedom_and_size():
    rng = np.random.default_rng(80)
    x = ar1(400, 0.2, rng)
    lb = ts.ljung_box(x, 10, model_df=2)
    xc = x - x.mean()
    r = np.array([xc[k:] @ xc[:-k] for k in range(1, 11)]) / (xc @ xc)
    q = 400 * 402 * np.sum(r ** 2 / (400 - np.arange(1, 11)))
    assert lb["statistic"] == pytest.approx(q, rel=1e-12) and lb["pvalue"] == pytest.approx(stats.chi2.sf(q, 8), rel=1e-12)       # df = lags - fitted ARMA parameters
    from statsmodels.stats.diagnostic import acorr_ljungbox
    assert lb["statistic"] == pytest.approx(float(acorr_ljungbox(x, lags=[10]).iloc[0, 0]), rel=1e-9)
    # size with the df adjustment on residuals of a fitted AR(1) (the use the adjustment exists for)
    R, rej, rej_nodf = 400, 0, 0
    for _ in range(R):
        y = ar1(300, 0.5, rng)
        phi = (y[1:] @ y[:-1]) / (y[:-1] @ y[:-1])
        e = y[1:] - phi * y[:-1]
        rej += ts.ljung_box(e, 10, model_df=1)["pvalue"] < 0.05
        rej_nodf += ts.ljung_box(e, 10, model_df=0)["pvalue"] < 0.05
    p, se = ratio(rej, R)
    assert abs(p - 0.05) < 4 * se + 0.015 and rej_nodf / R <= rej / R + 1e-12      # without the adjustment the test is conservative


def test_arch_lm_equals_fresh_nR2_and_names_the_demeaning_convention():
    rng = np.random.default_rng(90)
    g = np.zeros(600)
    s2 = np.ones(600)
    for t in range(1, 600):
        s2[t] = 0.2 + 0.5 * g[t - 1] ** 2 + 0.3 * s2[t - 1]
        g[t] = np.sqrt(s2[t]) * rng.standard_normal()
    for lags in (1, 5):
        e2 = (g - g.mean()) ** 2
        y = e2[lags:]
        X = np.column_stack([np.ones(len(y))] + [e2[lags - j: len(e2) - j] for j in range(1, lags + 1)])
        u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        stat = len(y) * (1 - u @ u / ((y - y.mean()) ** 2).sum())
        a = ts.arch_lm(g, lags)
        assert a["statistic"] == pytest.approx(stat, rel=1e-9) and a["pvalue"] == pytest.approx(stats.chi2.sf(stat, lags), rel=1e-9)
    from statsmodels.stats.diagnostic import het_arch
    zero_mean = g - g.mean()
    assert ts.arch_lm(zero_mean, 5)["statistic"] == pytest.approx(het_arch(zero_mean, nlags=5)[0], rel=1e-9)     # identical when the input is already centred
    shifted = g + 3.0
    assert abs(ts.arch_lm(shifted, 5)["statistic"] - het_arch(shifted, nlags=5)[0]) > 1.0                       # CONVENTION: production demeans internally, statsmodels squares the raw input
    R, n, rej = 400, 300, 0
    for _ in range(R):
        rej += ts.arch_lm(rng.standard_normal(n), 5)["pvalue"] < 0.05
    p, se = ratio(rej, R)
    assert abs(p - 0.05) < 4 * se + 0.015


def test_variance_ratio_equals_fresh_lo_mackinlay_and_has_size_and_power():
    rng = np.random.default_rng(100)
    lp = np.cumsum(0.01 * rng.standard_normal(1000))
    P = np.exp(lp)
    q = 5
    v = ts.variance_ratio(P, q)
    p_ = np.log(P)
    r = np.diff(p_)
    n = len(r)
    mu = (p_[-1] - p_[0]) / n
    s1 = ((r - mu) ** 2).sum() / (n - 1)
    m = q * (n - q + 1) * (1 - q / n)
    sq = sum((p_[i + q] - p_[i] - q * mu) ** 2 for i in range(n - q + 1)) / m
    vr = sq / s1
    z = (vr - 1) / np.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * n))
    d = (r - mu) ** 2
    theta = sum((2 * (q - j) / q) ** 2 * (n * (d[j:] * d[:-j]).sum() / d.sum() ** 2) for j in range(1, q))
    zs = (vr - 1) * np.sqrt(n) / np.sqrt(theta)
    assert v["vr"] == pytest.approx(vr, rel=1e-12) and v["z"] == pytest.approx(z, rel=1e-10) and v["z_robust"] == pytest.approx(zs, rel=1e-10)
    R, n_ = 400, 1000
    size = pow_ = 0
    for _ in range(R):
        size += ts.variance_ratio(np.exp(np.cumsum(0.01 * rng.standard_normal(n_))), 5)["p_robust"] < 0.05
        pow_ += ts.variance_ratio(np.exp(np.cumsum(0.01 * ar1(n_, 0.15, rng))), 5)["p_robust"] < 0.05
    (ps, se) = ratio(size, R)
    assert abs(ps - 0.05) < 4 * se + 0.02 and pow_ / R > 0.8


def test_hurst_rs_small_sample_bias_is_real_and_the_platform_correction_reduces_it():
    rng = np.random.default_rng(110)

    def raw_rs(r, min_window=10, n_windows=20):
        n = len(r)
        sizes = np.unique(np.logspace(np.log10(min_window), np.log10(n // 2), n_windows).astype(int))
        vals = []
        for s in sizes:
            k = n // s
            seg = r[: k * s].reshape(k, s)
            dev = np.cumsum(seg - seg.mean(1, keepdims=True), axis=1)
            vals.append(np.mean((dev.max(1) - dev.min(1)) / seg.std(1)))
        return np.polyfit(np.log(sizes), np.log(vals), 1)[0]

    for n in (100, 250, 1000):
        R = 150
        raw = np.array([raw_rs(rng.standard_normal(n)) for _ in range(R)])
        cor = np.array([ts.hurst_exponent(rng.standard_normal(n), "rs") for _ in range(R)])
        assert raw.mean() - 0.5 > 4 * raw.std(ddof=1) / np.sqrt(R)                                         # the raw estimator is biased upwards at every n
        assert abs(cor.mean() - 0.5) < abs(raw.mean() - 0.5)                                               # correction removes most of it


# ----------------------------------------------------------------------------------------------------------- cointegration / Granger
def test_engle_granger_matches_fresh_two_step_and_has_spurious_size_and_power():
    rng = np.random.default_rng(120)
    n = 300
    x = np.cumsum(rng.standard_normal(n))
    y = 1.0 + 0.8 * x + ar1(n, 0.5, rng)
    eg = ts.engle_granger(pd.Series(y), pd.Series(x), "c", maxlag=0, autolag=None)
    Z = np.column_stack([np.ones(n), x])
    u = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    st, *_ = adf_stat_fresh(u, 0, "n")
    assert eg["statistic"] == pytest.approx(st, abs=1e-9) and eg["pvalue"] == pytest.approx(float(mackinnonp(st, regression="c", N=2)), abs=1e-12)
    from statsmodels.tsa.stattools import coint
    assert eg["statistic"] == pytest.approx(coint(y, x, trend="c", maxlag=0, autolag=None)[0], abs=1e-8)
    R, rej_null, rej_alt = 300, 0, 0
    for _ in range(R):
        a, b = np.cumsum(rng.standard_normal(n)), np.cumsum(rng.standard_normal(n))
        rej_null += ts.engle_granger(a, b, "c")["pvalue"] < 0.05                                           # independent random walks: spurious regression, size should be nominal
        xx = np.cumsum(rng.standard_normal(n))
        rej_alt += ts.engle_granger(0.5 + 0.8 * xx + ar1(n, 0.5, rng), xx, "c")["pvalue"] < 0.05
    p, se = ratio(rej_null, R)
    assert abs(p - 0.05) < 4 * se + 0.03 and rej_alt / R > 0.9


def test_granger_equals_fresh_f_test_and_has_size():
    rng = np.random.default_rng(130)
    n = 250
    x = rng.standard_normal(n)
    y = ar1(n, 0.4, rng)
    g = ts.granger_causality(y, x, 3)
    for p in (1, 2, 3):
        dep = y[p:]
        R_ = np.column_stack([np.ones(n - p)] + [y[p - j: n - j] for j in range(1, p + 1)])
        U_ = np.column_stack([R_] + [x[p - j: n - j] for j in range(1, p + 1)])
        rss = lambda X: float(((dep - X @ np.linalg.lstsq(X, dep, rcond=None)[0]) ** 2).sum())
        F = ((rss(R_) - rss(U_)) / p) / (rss(U_) / (n - p - U_.shape[1]))
        assert g.loc[p, "F"] == pytest.approx(F, rel=1e-9) and g.loc[p, "pvalue"] == pytest.approx(stats.f.sf(F, p, n - p - U_.shape[1]), rel=1e-9)
    R, rej = 400, 0
    for _ in range(R):
        rej += ts.granger_causality(ar1(200, 0.4, rng), rng.standard_normal(200), 2).loc[2, "pvalue"] < 0.05
    pr, se = ratio(rej, R)
    assert abs(pr - 0.05) < 4 * se + 0.02


# ----------------------------------------------------------------------------------------------------------------------------- pins
@pytest.mark.xfail(strict=True, reason="PIN P29.2.05: kpss_test on a constant series returns statistic NaN together with p-value 0.01 (i.e. 'reject stationarity') instead of refusing the input. "
                   "Fails under --runxfail: the p-value is finite while the statistic is NaN.")
def test_pin_kpss_on_a_constant_series_never_reports_a_rejection_from_a_nan_statistic():
    try:
        r = ts.kpss_test(np.ones(100), "c")
    except ValueError:
        return
    assert np.isfinite(r.statistic) or np.isnan(r.pvalue)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.05: phillips_perron accepts 5 observations with a 6-lag Newey-West window and returns statistic -7.6 with p-value 0.0 (no minimum-sample or lags < n check). "
                   "Fails under --runxfail: no exception raised.")
def test_pin_phillips_perron_refuses_samples_shorter_than_its_bandwidth():
    with pytest.raises(ValueError):
        ts.phillips_perron(np.random.default_rng(0).standard_normal(5), "c")


@pytest.mark.xfail(strict=True, reason="PIN P29.2.05: ljung_box(model_df >= lags) returns a NaN p-value silently (chi-square with non-positive degrees of freedom) instead of raising. Fails under --runxfail: no exception.")
def test_pin_ljung_box_rejects_nonpositive_degrees_of_freedom():
    with pytest.raises(ValueError):
        ts.ljung_box(np.random.default_rng(0).standard_normal(200), 3, model_df=3)
