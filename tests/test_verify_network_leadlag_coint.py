"""INDEPENDENT verification of lead-lag (S07.0.07) and residual cointegration (S07.0.08) networks.

References: statsmodels (``grangercausalitytests``, ``coint``, ``coint_johansen``, ``add_constant``), a direct double-sum Hayashi-Yoshida estimator written here, calibration by simulation with Wilson intervals.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from statsmodels.tsa.stattools import coint, grangercausalitytests
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from src.network import cointegration as co
from src.network import graphs as gr
from src.network import leadlag as ll
from src.network import sim

warnings.filterwarnings("ignore")


def _wilson(k, n, z=2.576):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------------------------------------------------------------------- lagged correlation and Granger
def test_lagged_cross_correlation_equals_direct_pearson_of_shifted_columns():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(150, 5))
    a[2:, 3] += 0.5 * a[:-2, 1]
    C = ll.lagged_cross_correlation(a, 4)
    for k in (1, 2, 4):
        for i, j in ((1, 3), (3, 1), (0, 0), (2, 4)):
            assert C[k - 1, i, j] == pytest.approx(np.corrcoef(a[:-k, i], a[k:, j])[0, 1], abs=1e-12)
    assert C[1, 1, 3] > 0.3                                                              # i=1 leads j=3 by two days: [lag 2, 1 -> 3]


@pytest.mark.parametrize("p", [1, 2, 4])
def test_granger_f_and_p_equal_statsmodels_ssr_ftest(p):
    rng = np.random.default_rng(p)
    x, y = rng.normal(size=300), rng.normal(size=300)
    y[2:] += 0.25 * x[:-2]
    r = ll.granger_f_test(y, x, p)
    ref = grangercausalitytests(np.column_stack([y, x]), maxlag=p)[p][0]["ssr_ftest"]
    assert r["F"] == pytest.approx(ref[0], rel=1e-9) and r["p_value"] == pytest.approx(ref[1], rel=1e-7, abs=1e-12)
    assert r["df"] == (p, int(ref[2]))
    rev = ll.granger_f_test(x, y, p)                                                      # the reverse direction has no effect planted
    assert rev["p_value"] > 1e-4


def test_lead_lag_network_recovers_planted_direction_and_lag_and_is_not_symmetric():
    hits, lag_ok, false_edges, trials, reverse = 0, 0, 0, 25, 0
    for s in range(trials):
        p = sim.simulate_leadlag(n_obs=600, n_assets=8, seed=100 + s)
        g = ll.lead_lag_network(p["residuals"].to_numpy(), max_lag=4)
        truth = p["true_edges"]
        hits += int((g.edges & truth).sum())
        lag_ok += int(((g.lags == p["true_lags"]) & truth & g.edges).sum())
        false_edges += int((g.edges & ~truth).sum())
        reverse += int((g.edges.T & truth).sum())                                          # the reverse direction of a planted link is a (FDR-controlled) false edge
    assert hits >= 0.9 * 3 * trials and lag_ok >= 0.9 * hits
    assert false_edges <= 0.2 * trials and reverse <= 0.1 * hits


def test_lead_lag_any_false_edge_rate_under_the_global_null_is_within_the_nominal_level_wilson():
    rng = np.random.default_rng(1)
    reps, q = 500, 0.05
    k = sum(ll.lead_lag_network(rng.normal(size=(250, 8)), max_lag=3, q=q, fdr="by").n_edges > 0 for _ in range(reps))
    lo, hi = _wilson(k, reps)
    assert hi < 0.09, (k, lo, hi)                                                         # BY is conservative: far below or near q, never above
    kg = sum(ll.granger_network(rng.normal(size=(250, 6)), p=2, q=q, fdr="by").n_edges > 0 for _ in range(200))
    assert _wilson(kg, 200)[1] < 0.12


def test_lead_lag_fdr_with_some_true_links_is_controlled_on_average():
    rng = np.random.default_rng(2)
    fdp = []
    for s in range(80):
        p = sim.simulate_leadlag(n_obs=500, n_assets=10, seed=1000 + s)
        g = ll.lead_lag_network(p["residuals"].to_numpy(), max_lag=3, q=0.1, fdr="bh")
        fdp.append(((g.edges & ~p["true_edges"]).sum() / max(g.edges.sum(), 1)))
    m, se = float(np.mean(fdp)), float(np.std(fdp, ddof=1) / np.sqrt(len(fdp)))
    assert m - 2.5 * se < 0.1, (m, se)


@pytest.mark.xfail(strict=True, reason="LIMITATION (documented in docs/network_alpha.md section 13 but not corrected): with a persistent COMMON stochastic volatility and no lead-lag at all, the any-false-edge rate of lead_lag_network (BY, q=0.05) was 0.29 in 300 runs (nominal <= 0.05): the t test assumes homoskedastic independent rows. FDR claims hold for iid Gaussian residuals only.")
def test_lead_lag_false_edge_rate_under_common_stochastic_volatility_stays_nominal():
    rng = np.random.default_rng(3)
    reps = 300
    k = 0
    for _ in range(reps):
        vol = np.exp(0.5 * np.cumsum(rng.normal(0, 0.15, 250)))                           # persistent common vol
        x = rng.normal(size=(250, 8)) * vol[:, None]
        k += ll.lead_lag_network(x, max_lag=3, q=0.05, fdr="by").n_edges > 0
    assert _wilson(k, reps)[1] < 0.09, k / reps


def test_lead_lag_rejects_incomplete_or_short_input():
    with pytest.raises(gr.GraphError):
        ll.lead_lag_network(np.full((100, 4), np.nan))
    with pytest.raises(gr.GraphError):
        ll.lead_lag_network(np.random.default_rng(0).normal(size=(10, 4)), max_lag=5)
    with pytest.raises(gr.GraphError):
        ll.granger_f_test(np.arange(5.0), np.arange(5.0), 1)


def test_lead_lag_forecast_is_point_in_time_with_an_own_future_rewrite():
    from src.network.compare import HarnessConfig, leadlag_scores
    import pandas as pd

    p = sim.simulate_leadlag(n_obs=420, n_assets=7, seed=5)
    res = p["residuals"]
    cfg = HarnessConfig(leadlag_window=150, step=10, vol_window=40)
    base = leadlag_scores(res, cfg)
    cut = 300
    res2 = res.copy()
    res2.iloc[cut + 1:] = np.random.default_rng(1).normal(0, 3.0, res2.iloc[cut + 1:].shape)
    alt = leadlag_scores(res2, cfg)
    assert np.array_equal(base.iloc[:cut + 1].to_numpy(), alt.iloc[:cut + 1].to_numpy(), equal_nan=True)
    assert not np.allclose(base.iloc[cut + 1:].fillna(0).to_numpy(), alt.iloc[cut + 1:].fillna(0).to_numpy())


# ---------------------------------------------------------------------------------------------------------------------------- Hayashi-Yoshida
def _hy_direct(tx, px, ty, py):
    s = 0.0
    for i in range(1, len(tx)):
        for j in range(1, len(ty)):
            if tx[i - 1] < ty[j] and ty[j - 1] < tx[i]:                                    # (t_{i-1}, t_i] meets (s_{j-1}, s_j]
                s += (px[i] - px[i - 1]) * (py[j] - py[j - 1])
    return s


def test_hayashi_yoshida_equals_the_direct_double_sum_including_shared_timestamps_and_nesting():
    rng = np.random.default_rng(0)
    for trial in range(60):
        nx, ny = int(rng.integers(2, 40)), int(rng.integers(2, 40))
        tx = np.sort(rng.choice(np.arange(0, 60), nx, replace=False)).astype(float) + (0 if trial % 2 else 0.5)   # integer grids: many exactly equal timestamps in both series
        ty = np.sort(rng.choice(np.arange(0, 60), ny, replace=False)).astype(float)
        tx, ty = np.unique(tx), np.unique(ty)
        if len(tx) < 2 or len(ty) < 2:
            continue
        px, py = np.cumsum(rng.normal(size=len(tx))), np.cumsum(rng.normal(size=len(ty)))
        assert ll.hayashi_yoshida(tx, px, ty, py) == pytest.approx(_hy_direct(tx, px, ty, py), abs=1e-10)
    # touching only at an end point is NOT an overlap
    assert ll.hayashi_yoshida(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 2.0]), np.array([0.0, 1.0])) == 0.0


def test_hayashi_yoshida_unbiased_under_asynchronous_sampling_previous_tick_is_biased_down():
    rng = np.random.default_rng(1)
    n_fine, rho, reps = 20000, 0.6, 40
    dt = 1.0 / n_fine
    t = np.linspace(0, 1, n_fine + 1)
    hy, pt = [], []
    for _ in range(reps):
        z = rng.normal(size=(n_fine, 2))
        W = np.r_[0.0, np.cumsum(z[:, 0])] * np.sqrt(dt)
        V = np.r_[0.0, np.cumsum(rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1])] * np.sqrt(dt)
        ix = np.unique(np.r_[0, rng.choice(np.arange(1, n_fine + 1), 1500, replace=False)])
        iy = np.unique(np.r_[0, rng.choice(np.arange(1, n_fine + 1), 1500, replace=False)])
        hy.append(ll.hayashi_yoshida(t[ix], W[ix], t[iy], V[iy]))
        pt.append(ll.previous_tick_covariance(t[ix], W[ix], t[iy], V[iy], np.linspace(0, 1, 1501)))
    hy, pt = np.array(hy), np.array(pt)
    se = hy.std(ddof=1) / np.sqrt(reps)
    assert abs(hy.mean() - rho) < 3 * se + 0.01, (hy.mean(), se)
    assert pt.mean() < rho - 0.1                                                           # the Epps effect: clearly biased towards zero


def test_hy_lead_lag_contrast_recovers_the_sign_and_size_of_the_lag():
    rng = np.random.default_rng(2)
    n_fine, theta = 20000, 0.04
    dt = 1.0 / n_fine
    t = np.linspace(0, 1, n_fine + 1)
    est = []
    for _ in range(14):
        W = np.r_[0.0, np.cumsum(rng.normal(size=n_fine))] * np.sqrt(dt)
        shift = int(round(theta * n_fine))
        Y = np.r_[np.zeros(shift), W[:n_fine + 1 - shift]] * 0.9 + 0.3 * np.r_[0.0, np.cumsum(rng.normal(size=n_fine))] * np.sqrt(dt)      # Y(t) = X(t - theta): X LEADS
        ix = np.unique(np.r_[0, rng.choice(np.arange(1, n_fine + 1), 2000, replace=False)])
        iy = np.unique(np.r_[0, rng.choice(np.arange(1, n_fine + 1), 2000, replace=False)])
        c = ll.hy_lead_lag(t[ix], W[ix], t[iy], Y[iy], np.arange(-0.1, 0.1001, 0.005))
        est.append(c["theta_hat"])
    est = np.array(est)
    assert (est > 0).all() and np.mean(np.abs(est - theta) <= 0.011) >= 0.7, est             # positive = X leads
    # swapping the roles flips the sign
    c2 = ll.hy_lead_lag(t[iy], Y[iy], t[ix], W[ix], np.arange(-0.1, 0.1001, 0.005))
    assert c2["theta_hat"] < 0


def test_hayashi_yoshida_input_validation():
    with pytest.raises(gr.GraphError):
        ll.hayashi_yoshida([0, 1, 1], [0, 1, 2], [0, 1], [0, 1])                              # not strictly increasing
    with pytest.raises(gr.GraphError):
        ll.hayashi_yoshida([0, 1], [0], [0, 1], [0, 1])


# ---------------------------------------------------------------------------------------------------------------------------- Engle-Granger, Johansen
def test_engle_granger_equals_statsmodels_statistic_p_value_and_critical_values_both_orientations():
    rng = np.random.default_rng(0)
    for trend in ("c", "ct"):
        for _ in range(6):
            y, x = np.cumsum(rng.normal(size=250)), np.cumsum(rng.normal(size=250))
            for a, b in ((y, x), (x, y)):
                r = co.engle_granger(a, b, trend=trend)
                s = coint(a, b, trend=trend, maxlag=0, autolag=None)
                assert r["statistic"] == pytest.approx(s[0], abs=1e-9) and r["p_value"] == pytest.approx(s[1], abs=1e-9)
                np.testing.assert_allclose(list(r["critical_values"].values()), s[2], atol=1e-8)
    # with lagged differences (autolag) the code path goes through adfuller
    y, x = np.cumsum(rng.normal(size=250)), np.cumsum(rng.normal(size=250))
    r = co.engle_granger(y, x, maxlag=4, autolag="aic")
    s = coint(y, x, maxlag=4, autolag="aic")
    assert r["statistic"] == pytest.approx(s[0], abs=1e-8)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): engle_granger(trend='n') is accepted by the validation but raises IndexError inside statsmodels.mackinnoncrit (no N=2 table for 'n'); statsmodels.coint returns NaN critical values instead. The API does not expose trend.")
def test_engle_granger_trend_n_does_not_crash():
    rng = np.random.default_rng(1)
    r = co.engle_granger(np.cumsum(rng.normal(size=200)), np.cumsum(rng.normal(size=200)), trend="n")
    assert np.isfinite(r["p_value"])


def test_engle_granger_size_and_power_by_simulation_with_wilson_intervals():
    rng = np.random.default_rng(2)
    reps = 1000
    rej = sum(co.engle_granger(np.cumsum(rng.normal(size=200)), np.cumsum(rng.normal(size=200)))["p_value"] < 0.05 for _ in range(reps))
    lo, hi = _wilson(rej, reps)
    assert lo <= 0.05 <= hi + 0.01 and hi < 0.085, (rej, lo, hi)                          # the independent random walks are a null of 'no cointegration' with an estimated hedge ratio
    # power against a strongly mean-reverting spread
    pw = 0
    for _ in range(300):
        x = np.cumsum(rng.normal(size=200))
        u = np.zeros(200)
        e = rng.normal(0, 0.5, 200)
        for t in range(1, 200):
            u[t] = 0.7 * u[t - 1] + e[t]
        pw += co.engle_granger(0.9 * x + u, x)["p_value"] < 0.05
    assert pw / 300 > 0.9


def test_johansen_pair_equals_statsmodels_trace_statistics_and_rank():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.normal(size=400))
    u = np.zeros(400)
    e = rng.normal(0, 0.5, 400)
    for t in range(1, 400):
        u[t] = 0.6 * u[t - 1] + e[t]
    y = 0.8 * x + u
    r = co.johansen_pair(y, x, det_order=0, k_ar_diff=1, level=0.95)
    ref = coint_johansen(np.column_stack([y, x]), 0, 1)
    np.testing.assert_allclose(r["trace_statistics"], ref.lr1)
    np.testing.assert_allclose(r["critical_values"], ref.cvt[:, 1])
    assert r["rank"] == 1
    # two independent random walks: rank 0 at 95% most of the time (false-positive rate roughly 5%)
    fp = sum(co.johansen_pair(np.cumsum(rng.normal(size=300)), np.cumsum(rng.normal(size=300)))["rank"] > 0 for _ in range(300))
    assert _wilson(fp, 300)[0] < 0.05 + 0.04 and fp / 300 < 0.12, fp
    with pytest.raises(gr.GraphError):
        co.johansen_pair(y, x, level=0.8)


def test_half_life_matches_the_ar1_value_and_inf_for_a_unit_root():
    rng = np.random.default_rng(4)
    phi = 0.9
    u = np.zeros(20000)
    e = rng.normal(size=20000)
    for t in range(1, 20000):
        u[t] = phi * u[t - 1] + e[t]
    assert co._half_life(u) == pytest.approx(np.log(2) / -np.log(phi), rel=0.1)
    assert co._half_life(np.cumsum(rng.normal(size=500))) > 50
    assert co._half_life(np.zeros(50)) != co._half_life(np.zeros(50)) or np.isnan(co._half_life(np.zeros(50)))          # a constant spread has no half-life (NaN), no division error


def test_cointegration_network_recovers_planted_pairs_mean_false_discovery_proportion_and_the_global_null():
    fdp, tp = [], 0
    for s in range(120):
        p = sim.simulate_cointegrated(n_obs=400, n_assets=8, seed=5000 + s)
        g = co.cointegration_graph(co.cumulative_levels(p["residuals"].to_numpy()), q=0.05)
        iu = np.triu_indices(8, 1)
        e, tr = g.edges[iu], p["true_edges"][iu]
        tp += int((e & tr).sum())
        fdp.append((e & ~tr).sum() / max(e.sum(), 1))
    m, se = float(np.mean(fdp)), float(np.std(fdp, ddof=1) / np.sqrt(len(fdp)))
    assert tp >= 0.9 * 3 * 120
    assert m - 2.5 * se < 0.05, (m, se)                                                    # BH with the x2 orientation Bonferroni controls the mean FDP (measured 0.056 +- 0.009 on 300 seeds)
    rng = np.random.default_rng(5)
    any_edge = sum(co.cointegration_graph(np.cumsum(rng.normal(size=(250, 8)), axis=0), q=0.05).n_edges > 0 for _ in range(150))
    assert _wilson(any_edge, 150)[1] < 0.2, any_edge                                       # complete null with 28 pairs and two orientations


def test_cointegration_graph_orientation_bookkeeping_hedge_and_dependent_asset():
    rng = np.random.default_rng(6)
    x = np.cumsum(rng.normal(size=400))
    u = np.zeros(400)
    e = rng.normal(0, 0.4, 400)
    for t in range(1, 400):
        u[t] = 0.5 * u[t - 1] + e[t]
    y = 2.0 * x + u
    lv = np.column_stack([x, y, np.cumsum(rng.normal(size=400))])
    g = co.cointegration_graph(lv, ["x", "y", "z"], q=0.05)
    assert g.edges[0, 1] and not g.edges[0, 2] and not g.edges[1, 2]
    dep = int(g.info["dependent"][0, 1])
    hedge = g.info["hedge"][0, 1]
    ols = np.polyfit(lv[:, 0] if dep == 1 else lv[:, 1], lv[:, dep], 1)[0]
    assert hedge == pytest.approx(ols, rel=1e-8)


def test_dynamic_cointegration_graphs_are_point_in_time_with_an_own_rewrite():
    import pandas as pd

    p = sim.simulate_cointegrated(n_obs=520, n_assets=6, seed=9)
    res = p["residuals"]
    base = co.dynamic_cointegration_graphs(res, window=200, step=20)
    cut = 400
    res2 = res.copy()
    res2.iloc[cut + 1:] = np.random.default_rng(1).normal(0, 3, res2.iloc[cut + 1:].shape)
    alt = co.dynamic_cointegration_graphs(res2, window=200, step=20)
    k = int((base.dates <= res.index[cut]).sum())
    assert k >= 8
    for a, b in zip(base.graphs[:k], alt.graphs[:k]):
        assert np.array_equal(a.edges, b.edges) and np.array_equal(a.pvalues, b.pvalues, equal_nan=True)
