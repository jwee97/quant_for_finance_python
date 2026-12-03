"""Lead-lag networks (S07.0.07) and residual cointegration networks (S07.0.08): analytical examples, agreement with statsmodels, size and power by simulation (Wilson intervals), planted-network recovery,
point-in-time proofs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.network import cointegration as co
from src.network import graphs as gr
from src.network import leadlag as ll
from src.network import pit


def wilson(k, n, z=2.576):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _var(n, N, links, seed, noise=1.0):
    """x_j[t] = sum_i a_ij x_i[t - lag] + e: links = [(i, j, lag, coef)]"""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, (n + 10, N))
    for t in range(10, n + 10):
        for i, j, lag, a in links:
            x[t, j] += a * x[t - lag, i]
    return x[10:]


def test_lagged_cross_correlation_matches_pearson_on_overlapping_rows():
    x = np.random.default_rng(0).normal(size=(200, 4))
    C = ll.lagged_cross_correlation(x, 3)
    for k in (1, 2, 3):
        for i, j in [(0, 1), (2, 0), (3, 3)]:
            assert abs(C[k - 1, i, j] - np.corrcoef(x[:-k, i], x[k:, j])[0, 1]) < 1e-12


def test_planted_lead_lag_is_recovered_with_direction_and_lag_and_the_null_is_controlled():
    links = [(0, 1, 2, 0.5), (3, 4, 1, 0.4), (5, 2, 3, 0.45)]
    truth = np.zeros((8, 8), bool)
    for i, j, *_ in links:
        truth[i, j] = True
    tp = fp = 0
    n_rep = 20
    lagok = 0
    for s in range(n_rep):
        g = ll.lead_lag_network(_var(1000, 8, links, s), q=0.05, max_lag=4)
        tp += (g.edges & truth).sum()
        fp += (g.edges & ~truth).sum()
        lagok += int(g.lags[0, 1] == 2) + int(g.lags[3, 4] == 1) + int(g.lags[5, 2] == 3)
    assert tp / (3 * n_rep) > 0.95 and lagok / (3 * n_rep) > 0.9
    assert fp / (n_rep * (56 - 3)) < 0.01                                          # false edges are rare among the 53 non-edges (BY control)
    # the direction is not symmetric
    g = ll.lead_lag_network(_var(1000, 8, links, 0), q=0.05, max_lag=4)
    assert g.edges[0, 1] and not g.edges[1, 0]
    assert g.leader_score()["X0"] > 0 > g.leader_score()["X1"]


def test_lead_lag_null_any_false_edge_rate_by_simulation():
    hits = sum(ll.lead_lag_network(np.random.default_rng(s).normal(size=(400, 8)), q=0.05).n_edges > 0 for s in range(150))
    lo, hi = wilson(hits, 150)
    assert hi < 0.15, (hits, lo, hi)                                              # BY is conservative: the rate stays below the nominal level


@pytest.mark.parametrize("p", [1, 2])
def test_granger_f_equals_statsmodels(p):
    from statsmodels.tsa.stattools import grangercausalitytests

    x = _var(300, 2, [(0, 1, 1, 0.4)], 5)
    mine = ll.granger_f_test(x[:, 1], x[:, 0], p)
    ref = grangercausalitytests(x[:, [1, 0]], maxlag=p)[p][0]["ssr_ftest"]
    np.testing.assert_allclose(mine["F"], ref[0], rtol=1e-9)
    np.testing.assert_allclose(mine["p_value"], ref[1], rtol=1e-8)
    assert mine["df"] == (int(ref[3]), int(ref[2]))


def test_granger_network_direction_and_null():
    x = _var(800, 6, [(0, 1, 1, 0.5), (2, 3, 1, 0.4)], 1)
    g = ll.granger_network(x, q=0.05, p=2)
    assert g.edges[0, 1] and g.edges[2, 3] and not g.edges[1, 0] and not g.edges[3, 2]
    assert g.n_edges <= 4
    hits = sum(ll.granger_network(np.random.default_rng(s).normal(size=(300, 5)), q=0.05).n_edges > 0 for s in range(60))
    assert hits / 60 < 0.15


def test_hayashi_yoshida_hand_example_and_brute_force_agreement():
    assert ll.hayashi_yoshida([0, 1, 2], [0, 1, 3], [0, 2], [0, 4]) == pytest.approx(12.0)
    rng = np.random.default_rng(3)
    tx, ty = np.sort(rng.uniform(0, 1, 40)), np.sort(rng.uniform(0, 1, 55))
    tx, ty = np.r_[0.0, tx], np.r_[0.0, ty]
    px, py = np.cumsum(rng.normal(size=len(tx))), np.cumsum(rng.normal(size=len(ty)))
    brute = 0.0
    for i in range(1, len(tx)):
        for j in range(1, len(ty)):
            if tx[i - 1] < ty[j] and ty[j - 1] < tx[i]:
                brute += (px[i] - px[i - 1]) * (py[j] - py[j - 1])
    assert ll.hayashi_yoshida(tx, px, ty, py) == pytest.approx(brute, rel=1e-12)
    with pytest.raises(gr.GraphError):
        ll.hayashi_yoshida([0, 1, 1], [0, 1, 2], [0, 1], [0, 1])


def _bm_pair(rho, n_fine, rng, T=1.0):
    dt = T / n_fine
    z = rng.normal(size=(n_fine, 2))
    inc = np.column_stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]]) * np.sqrt(dt)
    return np.r_[0.0, np.cumsum(inc[:, 0])], np.r_[0.0, np.cumsum(inc[:, 1])], np.linspace(0, T, n_fine + 1)


def test_hy_is_unbiased_for_asynchronous_data_and_previous_tick_sampling_is_biased_down():
    rng = np.random.default_rng(11)
    rho = 0.6
    hy, pt = [], []
    for _ in range(300):
        X, Y, t = _bm_pair(rho, 4000, rng)
        ix = np.unique(np.r_[0, np.sort(rng.choice(np.arange(1, 4001), 120, replace=False))])
        iy = np.unique(np.r_[0, np.sort(rng.choice(np.arange(1, 4001), 120, replace=False))])
        hy.append(ll.hayashi_yoshida(t[ix], X[ix], t[iy], Y[iy]))
        pt.append(ll.previous_tick_covariance(t[ix], X[ix], t[iy], Y[iy], np.linspace(0, 1, 301)))
    hy, pt = np.array(hy), np.array(pt)
    se = hy.std(ddof=1) / np.sqrt(len(hy))
    assert abs(hy.mean() - rho) < 3.5 * se, (hy.mean(), se)
    assert pt.mean() < rho - 8 * pt.std(ddof=1) / np.sqrt(len(pt))                # Epps effect: previous-tick on a grid finer than the sampling is biased towards zero


def test_hy_lead_lag_contrast_recovers_a_planted_lead():
    rng = np.random.default_rng(2)
    theta0, ok = 0.04, 0
    for rep in range(20):
        n = 20000
        dt = 1.0 / n
        W = np.r_[0.0, np.cumsum(rng.normal(size=n))] * np.sqrt(dt)
        V = np.r_[0.0, np.cumsum(rng.normal(size=n))] * np.sqrt(dt)
        t = np.linspace(0, 1, n + 1)
        shift = int(theta0 * n)
        Xf = W
        Yf = np.r_[np.zeros(shift), W[:n + 1 - shift]] * 0.9 + 0.3 * V               # Y(t) = 0.9 X(t - theta0) + independent noise: X leads Y by theta0
        ix = np.unique(np.r_[0, np.sort(rng.choice(np.arange(1, n + 1), 2500, replace=False))])
        iy = np.unique(np.r_[0, np.sort(rng.choice(np.arange(1, n + 1), 2500, replace=False))])
        r = ll.hy_lead_lag(t[ix], Xf[ix], t[iy], Yf[iy], np.arange(-0.1, 0.1001, 0.005))
        ok += abs(r["theta_hat"] - theta0) <= 0.011
    assert ok >= 17, ok


# ------------------------------------------------------------------------------------------------------------------------------------ cointegration
def _walk(n, rng):
    return np.cumsum(rng.normal(size=n))


def test_engle_granger_equals_statsmodels_coint():
    from statsmodels.tsa.stattools import coint

    rng = np.random.default_rng(0)
    x = _walk(300, rng)
    y = 0.7 * x + rng.normal(size=300)
    mine = co.engle_granger(y, x, "c", maxlag=0, autolag=None)
    ref = coint(y, x, trend="c", maxlag=0, autolag=None)
    np.testing.assert_allclose(mine["statistic"], ref[0], rtol=1e-9)
    np.testing.assert_allclose(mine["p_value"], ref[1], rtol=1e-8)
    np.testing.assert_allclose([mine["critical_values"]["1%"], mine["critical_values"]["5%"], mine["critical_values"]["10%"]], ref[2], rtol=1e-8)
    assert mine["critical_values"]["5%"] < -3.3                                    # the Engle-Granger value, not the -2.86 of a plain Dickey-Fuller test
    np.testing.assert_allclose(mine["hedge"], np.polyfit(x, y, 1)[0], rtol=1e-9)


def test_engle_granger_size_and_power_by_simulation():
    rng = np.random.default_rng(1)
    reps = 400
    rej = sum(co.engle_granger(_walk(250, rng), _walk(250, rng), maxlag=0)["p_value"] < 0.05 for _ in range(reps))
    lo, hi = wilson(rej, reps)
    assert lo < 0.05 < hi, (rej / reps, lo, hi)                                    # nominal size holds for independent random walks
    pow_ = 0
    for _ in range(200):
        x = _walk(250, rng)
        u = np.zeros(250)
        e = rng.normal(size=250)
        for t in range(1, 250):
            u[t] = 0.8 * u[t - 1] + e[t]
        pow_ += co.engle_granger(0.8 * x + u, x, maxlag=0)["p_value"] < 0.05
    assert pow_ / 200 > 0.6
    # a standard ADF critical value (-2.86) on the regression residual would over-reject: that is why the EG critical values matter
    naive = sum(co.engle_granger(_walk(250, rng), _walk(250, rng), maxlag=0)["statistic"] < -2.86 for _ in range(300)) / 300
    assert naive > 0.10


def test_half_life_of_a_planted_ar1_spread():
    rng = np.random.default_rng(2)
    phi = 0.9
    u = np.zeros(4000)
    for t in range(1, 4000):
        u[t] = phi * u[t - 1] + rng.normal()
    assert abs(co._half_life(u) - np.log(2) / -np.log(phi)) < 1.0


def test_johansen_pair_matches_statsmodels_and_finds_the_planted_rank():
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    rng = np.random.default_rng(4)
    x = _walk(400, rng)
    y = 1.5 * x + rng.normal(size=400)
    out = co.johansen_pair(y, x)
    ref = coint_johansen(np.column_stack([y, x]), 0, 1)
    np.testing.assert_allclose(out["trace_statistics"], ref.lr1)
    assert out["rank"] == 1
    assert co.johansen_pair(_walk(400, rng), _walk(400, rng))["rank"] in (0, 1)
    ranks = [co.johansen_pair(_walk(300, np.random.default_rng(s)), _walk(300, np.random.default_rng(1000 + s)))["rank"] for s in range(60)]
    assert np.mean(np.array(ranks) >= 1) < 0.2
    with pytest.raises(gr.GraphError):
        co.johansen_pair(x, y, level=0.8)


def _cointegrated_panel(n, N, pairs, seed):
    rng = np.random.default_rng(seed)
    levels = np.column_stack([_walk(n, rng) for _ in range(N)])
    for i, j in pairs:
        u = np.zeros(n)
        e = rng.normal(0, 0.5, n)
        for t in range(1, n):
            u[t] = 0.7 * u[t - 1] + e[t]
        levels[:, j] = 0.9 * levels[:, i] + u                                      # j shares i's stochastic trend
    return levels


def test_cointegration_network_recovers_planted_pairs_and_controls_false_edges():
    pairs = [(0, 1), (2, 3), (4, 5)]
    truth = np.zeros((10, 10), bool)
    for i, j in pairs:
        truth[i, j] = truth[j, i] = True
    tp = fp = 0
    for s in range(12):
        g = co.cointegration_graph(_cointegrated_panel(300, 10, pairs, s), q=0.05)
        tp += (g.edges & truth).sum() // 2
        fp += (g.edges & ~truth).sum() // 2
    assert tp / (3 * 12) > 0.8
    assert fp / (12 * (45 - 3)) < 0.02
    assert g.info["n_pairs_tested"] == 45


def test_dynamic_cointegration_graphs_are_point_in_time():
    n = 300
    lev = _cointegrated_panel(n, 5, [(0, 1)], 3)
    res = pd.DataFrame(np.diff(lev, axis=0, prepend=0.0), index=pd.bdate_range("2020-01-01", periods=n), columns=list("ABCDE"))
    def build(d):
        gs = co.dynamic_cointegration_graphs(d, window=120, step=20)
        return {"dates": gs.dates, "values": np.array([np.nan_to_num(g.pvalues, nan=-1.0) for g in gs.graphs])}
    assert pit.rewrite_future_check(build, res, res.index[240])["passed"]
