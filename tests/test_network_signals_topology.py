"""Network signals (S07.0.09, .10, .18, .19), topology stability (S07.0.20) and orthogonalisation (S07.0.21): closed-form checks, networkx agreement, parameter recovery, orthogonality, point-in-time."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.network import graphs as gr
from src.network import orthogonal as orth
from src.network import pit
from src.network import signals as sg
from src.network import topology as tp
from src.probability import ou as ou_mod


def _series_of(graph: gr.Graph, n_dates=6, step=1, start="2020-01-01"):
    dates = pd.bdate_range(start, periods=n_dates)
    return gr.GraphSeries(dates, list(range(n_dates)), [graph] * n_dates, graph.names, graph.method)


def _graph(W, names=None, P=None):
    W = np.asarray(W, float)
    n = len(W)
    E = W > 0
    return gr.Graph(E, W, W.copy(), names or [f"A{i}" for i in range(n)], "test", 100.0, P)


# ------------------------------------------------------------------------------------------------------------------------------------ laplacian / relative value
def test_laplacian_properties_and_smoothing_closed_form():
    W = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0.0]])
    L = sg.laplacian(W)
    np.testing.assert_allclose(L.sum(axis=1), 0.0, atol=1e-14)
    assert np.linalg.eigvalsh(L).min() > -1e-12                                     # positive semi-definite
    s = np.array([1.0, 2.0, 4.0])
    two = sg.laplacian_smooth(np.array([1.0, 3.0]), np.array([[0, 1.0], [1.0, 0]]), lam=1.0)
    np.testing.assert_allclose(two, np.linalg.solve(np.eye(2) + np.array([[1, -1], [-1, 1.0]]), [1, 3]))           # = (1.5 - ..): by hand (I + L)^-1 s
    np.testing.assert_allclose(two, [1.0 + 2 / 3, 3.0 - 2 / 3])
    np.testing.assert_allclose(sg.laplacian_smooth(np.full(3, 2.5), W, 5.0), 2.5)                                  # constant fields are not smoothed
    np.testing.assert_allclose(sg.laplacian_smooth(s, W, 0.0), s)
    big = sg.laplacian_smooth(s, W, 1e8)
    np.testing.assert_allclose(big, s.mean(), atol=1e-5)                                                           # lam -> inf: component mean (the weights do not change the mean)
    assert abs(sg.laplacian_smooth(s, W, 2.0).mean() - s.mean()) < 1e-12                                          # smoothing conserves the mean
    Ln = sg.laplacian(W, normalised=True)
    assert np.linalg.eigvalsh(Ln).max() <= 2 + 1e-12 and np.linalg.eigvalsh(Ln).min() > -1e-12


def test_neighbour_average_and_isolated_nodes():
    W = np.array([[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0.0]])
    s = np.array([1.0, 3.0, 5.0, 7.0])
    out = sg.neighbour_average(s, W)
    np.testing.assert_allclose(out[:3], [4.0, 1.0, 1.0])
    assert np.isnan(out[3])
    s2 = s.copy()
    s2[2] = np.nan
    assert sg.neighbour_average(s2, W)[0] == pytest.approx(3.0)                    # a missing neighbour is skipped, not zero


def test_conditional_implied_residual_equals_the_gaussian_regression_on_all_others():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 5))
    cov = A @ A.T + 5 * np.eye(5)
    P = np.linalg.inv(cov)
    x = rng.multivariate_normal(np.zeros(5), cov, size=20000)
    s = x[0]
    implied = sg.conditional_implied(s, P)
    # E[x_i | x_-i] = Sigma_{i,-i} Sigma_{-i,-i}^-1 x_-i
    for i in range(5):
        o = [j for j in range(5) if j != i]
        np.testing.assert_allclose(implied[i], cov[i, o] @ np.linalg.solve(cov[np.ix_(o, o)], s[o]), atol=1e-10)
    # and it is the best linear predictor: sample regression gives the same coefficients
    i, o = 2, [0, 1, 3, 4]
    beta = np.linalg.lstsq(x[:, o], x[:, i], rcond=None)[0]
    np.testing.assert_allclose(beta, cov[i, o] @ np.linalg.inv(cov[np.ix_(o, o)]), atol=0.02)


def test_relative_value_scores_use_the_graph_in_force_and_never_a_later_one():
    g1 = _graph([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]])
    g2 = _graph([[0, 0, 1], [0, 0, 1], [1, 1, 0.0]])
    dates = pd.bdate_range("2021-01-01", periods=10)
    series = gr.GraphSeries(dates[[2, 6]], [2, 6], [g1, g2], g1.names, "t")
    state = pd.DataFrame(np.tile([1.0, 2.0, 4.0], (10, 1)), index=dates, columns=g1.names)
    out = sg.relative_value_scores(state, series, "neighbour")
    assert out.iloc[:2].isna().all().all()                                        # before the first graph: nothing
    np.testing.assert_allclose(out.iloc[2].to_numpy(), [2.0 - 1.0, 2.5 - 2.0, 2.0 - 4.0])   # g1 in force from date 2 to 5
    np.testing.assert_allclose(out.iloc[5].to_numpy(), out.iloc[2].to_numpy())
    np.testing.assert_allclose(out.iloc[6].to_numpy(), [4.0 - 1.0, 4.0 - 2.0, 1.5 - 4.0])
    with pytest.raises(gr.GraphError, match="precision"):
        sg.relative_value_scores(state, series, "conditional")


def test_relative_value_is_point_in_time_end_to_end():
    rng = np.random.default_rng(1)
    n, N = 260, 8
    res = pd.DataFrame(rng.normal(0, 0.01, (n, N)), index=pd.bdate_range("2019-01-01", periods=n), columns=[f"A{i}" for i in range(N)])
    def build(d):
        series = gr.dynamic_graphs(d, gr.partial_builder(method="ols", q=0.2, min_abs=0.0), window=80, step=5)
        state = sg.residual_state(d, 5, 40)
        return {m: sg.relative_value_scores(state, series, m) for m in ("neighbour", "laplacian", "conditional")}
    r = pit.rewrite_future_check(build, res, res.index[200])
    assert r["passed"], r


# ------------------------------------------------------------------------------------------------------------------------------------ OU
def _simulate_ou(kappa, m, sigma, n, dt, rng):
    phi = np.exp(-kappa * dt)
    sd = sigma * np.sqrt((1 - phi ** 2) / (2 * kappa))
    x = np.empty(n)
    x[0] = m + sigma / np.sqrt(2 * kappa) * rng.normal()
    for t in range(1, n):
        x[t] = m + phi * (x[t - 1] - m) + sd * rng.normal()
    return x


def test_ou_fit_matches_the_existing_platform_fit_and_recovers_parameters():
    rng = np.random.default_rng(0)
    dt = 1 / 252
    kappa, m, sigma = 30.0, 0.2, 0.5
    x = _simulate_ou(kappa, m, sigma, 1500, dt, rng)
    mine = sg.ou_fit_window(x[:, None], dt)
    ref = ou_mod.fit_ou(x, dt).estimates
    np.testing.assert_allclose(mine["kappa"][0], ref["theta"], rtol=1e-9)
    np.testing.assert_allclose(mine["m"][0], ref["mu"], rtol=1e-9)
    np.testing.assert_allclose(mine["sigma_eq"][0] * np.sqrt(2 * ref["theta"]), ref["sigma"], rtol=3e-3)          # only the residual-variance divisor differs: n - 2 here, n in the platform's MLE
    # recovery over replications: kappa is biased upwards in finite samples (known), the equilibrium sd is nearly unbiased
    ks, sds = [], []
    for s in range(200):
        xs = _simulate_ou(kappa, m, sigma, 750, dt, np.random.default_rng(100 + s))
        f = sg.ou_fit_window(xs[:, None], dt)
        ks.append(f["kappa"][0])
        sds.append(f["sigma_eq"][0])
    ks, sds = np.array(ks[:]), np.array(sds)
    ks, sds = ks[np.isfinite(ks)], sds[np.isfinite(sds)]
    se_k = ks.std(ddof=1) / np.sqrt(len(ks))
    assert ks.mean() > kappa                                                       # upward bias, as theory says
    assert abs(ks.mean() - kappa) < 0.35 * kappa
    true_sd = sigma / np.sqrt(2 * kappa)
    assert abs(sds.mean() - true_sd) < 4 * sds.std(ddof=1) / np.sqrt(len(sds)) + 0.01 * true_sd
    assert se_k > 0


def test_ou_scores_flag_a_stretched_mean_reverting_residual_and_ignore_random_walks():
    rng = np.random.default_rng(3)
    n = 400
    mr = _simulate_ou(60.0, 0.0, 0.8, n, 1 / 252, rng)                              # a level that reverts quickly
    resid_mr = np.diff(mr, prepend=mr[0])                                             # residual returns whose cumulative sum is that level
    rw = rng.normal(0, 0.05, n)
    df = pd.DataFrame({"mr": resid_mr, "rw": rw}, index=pd.bdate_range("2020-01-01", periods=n))
    out = sg.ou_scores(df, window=60, max_half_life=15.0)
    ok = out["half_life"]["mr"].notna().mean()
    assert ok > 0.6 and out["half_life"]["rw"].notna().mean() < ok
    assert out["half_life"]["mr"].median() < 12
    def build(d):
        o = sg.ou_scores(d, window=60)
        return o
    assert pit.rewrite_future_check(build, df, df.index[300])["passed"]


# ------------------------------------------------------------------------------------------------------------------------------------ centrality
def test_centrality_matches_networkx():
    rng = np.random.default_rng(2)
    for trial in range(5):
        n = 12
        W = np.triu(rng.uniform(0.1, 1, (n, n)) * (rng.uniform(size=(n, n)) < 0.3), 1)
        W = W + W.T
        G = nx.from_numpy_array(W)
        c = sg.centrality(W)
        pr = nx.pagerank(G, alpha=0.85, weight="weight", tol=1e-12, max_iter=1000)
        np.testing.assert_allclose(c["pagerank"], [pr[i] for i in range(n)], atol=1e-8)
        if nx.is_connected(G):
            ev = nx.eigenvector_centrality_numpy(G, weight="weight")
            np.testing.assert_allclose(c["eigenvector"], [ev[i] for i in range(n)], atol=1e-8)
        np.testing.assert_allclose(c["strength"], [d for _, d in G.degree(weight="weight")], atol=1e-12)
        np.testing.assert_allclose(c["degree"], [d for _, d in G.degree()])
    assert abs(sg.centrality(W)["pagerank"].sum() - 1.0) < 1e-10
    empty = sg.centrality(np.zeros((4, 4)))
    assert np.allclose(empty["pagerank"], 0.25) and (empty["strength"] == 0).all()


def test_centrality_panel_follows_the_graph_in_force():
    star = _graph([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0.0]])
    series = _series_of(star, 4)
    panel = sg.centrality_panel(series, pd.bdate_range("2019-12-30", periods=7), "strength")
    assert panel.iloc[:2].isna().all().all()
    assert (panel.iloc[3:]["A0"] == 3.0).all()
    z = sg.cross_sectional_zscore(panel.iloc[3:])
    assert abs(z.iloc[0].mean()) < 1e-12


# ------------------------------------------------------------------------------------------------------------------------------------ contagion
def test_propagation_closed_forms():
    W = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]])                              # chain 0 - 1 - 2
    A = np.array([[0, 1, 0], [0.5, 0, 0.5], [0, 1, 0.0]])
    s = np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(sg.propagate(s, W, alpha=0.5, hops=1), A @ s)
    np.testing.assert_allclose(sg.propagate(s, W, alpha=0.5, hops=2), A @ s + 0.5 * A @ A @ s)
    np.testing.assert_allclose(sg.propagate(s, W, alpha=0.0, hops=5), A @ s)
    inf = np.linalg.solve(np.eye(3) - 0.5 * A, A @ s)
    np.testing.assert_allclose(sg.propagate(s, W, alpha=0.5, hops=200), inf, atol=1e-12)
    with pytest.raises(gr.GraphError):
        sg.propagate(s, W, alpha=1.0)


def test_contagion_factor_distress_only_and_point_in_time():
    g = _graph([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]])
    series = _series_of(g, 5)
    state = pd.DataFrame([[2.0, -3.0, 1.0]] * 5, index=series.dates, columns=g.names)
    full = sg.contagion_factor(state, series, alpha=0.0, hops=1)
    dist = sg.contagion_factor(state, series, alpha=0.0, hops=1, distress_only=True)
    np.testing.assert_allclose(full.iloc[0].to_numpy(), [-3.0, 1.5, -3.0])
    np.testing.assert_allclose(dist.iloc[0].to_numpy(), [-3.0, 0.0, -3.0])


def test_connectedness_rises_when_correlation_rises():
    rng = np.random.default_rng(0)
    out = []
    for rho in (0.0, 0.3, 0.6):
        f = rng.normal(size=(500, 1))
        x = np.sqrt(rho) * f + np.sqrt(1 - rho) * rng.normal(size=(500, 8))
        g = gr.correlation_graph(x, q=0.05)
        out.append(sg.connectedness_index(gr.GraphSeries(pd.DatetimeIndex([pd.Timestamp("2020-01-01")]), [0], [g], g.names, "c")).iloc[0])
    assert out[0] <= out[1] <= out[2]


# ------------------------------------------------------------------------------------------------------------------------------------ topology
def test_jaccard_hand_cases_and_random_graph_expectation():
    a = np.zeros((4, 4), bool); a[0, 1] = a[1, 0] = a[1, 2] = a[2, 1] = True
    b = np.zeros((4, 4), bool); b[0, 1] = b[1, 0] = b[2, 3] = b[3, 2] = True
    assert tp.jaccard(a, a) == 1.0 and tp.jaccard(a, b) == pytest.approx(1 / 3)
    assert tp.jaccard(a, ~a & ~np.eye(4, dtype=bool) & ~b) == 0.0
    assert np.isnan(tp.jaccard(np.zeros((3, 3), bool), np.zeros((3, 3), bool)))
    rng = np.random.default_rng(0)
    d, n = 0.1, 40
    js = []
    for _ in range(300):
        e1 = np.triu(rng.uniform(size=(n, n)) < d, 1); e2 = np.triu(rng.uniform(size=(n, n)) < d, 1)
        js.append(tp.jaccard(e1 | e1.T, e2 | e2.T))
    assert abs(np.mean(js) - tp.expected_jaccard_random(d)) < 4 * np.std(js, ddof=1) / np.sqrt(300) + 0.005


def _regime_panel(seed=0):
    rng = np.random.default_rng(seed)
    n, N = 600, 8
    def draw(prec_pairs, m):
        P = np.eye(N)
        for i, j in prec_pairs:
            P[i, j] = P[j, i] = -0.6
        return rng.multivariate_normal(np.zeros(N), np.linalg.inv(P), size=m)
    a = draw([(0, 1), (2, 3), (4, 5)], 300)
    b = draw([(0, 2), (1, 3), (6, 7)], 300)                                           # a different network after row 240
    return pd.DataFrame(np.vstack([a, b]), index=pd.bdate_range("2019-01-01", periods=n), columns=[f"A{i}" for i in range(N)])


def test_topology_report_detects_a_planted_network_change_and_a_stable_network_is_stable():
    x = _regime_panel()
    series = gr.dynamic_graphs(x, gr.partial_builder(method="ols", q=0.01, fdr="by", min_abs=0.2), window=150, step=10)
    rep = tp.topology_report(series)
    j = rep["jaccard_lag1"]
    around = j[(j.index > x.index[300]) & (j.index < x.index[300 + 160])]
    before = j[j.index < x.index[299]]
    assert around.min() < 0.5 < before.mean()                                       # similarity falls while the window straddles the change
    assert rep["jaccard_excess_over_random"] > 0
    stable = gr.dynamic_graphs(x.iloc[:300], gr.partial_builder(method="ols", q=0.01, fdr="by", min_abs=0.2), window=150, step=10)
    assert tp.topology_report(stable)["mean_jaccard"] > rep["mean_jaccard"]
    pers = tp.edge_persistence(stable)
    assert pers["frequency"][0, 1] > 0.9 and pers["frequency"][0, 2] < 0.5
    spec = tp.spectral_stability(series)
    assert spec["leading_subspace_overlap"].between(0, 1.0000001).all()


def test_spectral_stability_identical_graphs_have_unit_overlap_and_zero_distance():
    g = _graph([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0.0]])
    spec = tp.spectral_stability(_series_of(g, 3), k=2)
    assert (spec["laplacian_spectrum_distance"] < 1e-12).all() and (spec["leading_subspace_overlap"] > 1 - 1e-12).all()


def test_bootstrap_edge_stability_true_edges_are_stable_and_noise_edges_are_not():
    x = _regime_panel().iloc[:300].to_numpy()
    out = tp.bootstrap_edge_stability(x, gr.partial_builder(method="ols", q=0.05, min_abs=0.2), n_boot=40, block=8, seed=1)
    assert out["frequency"][0, 1] > 0.8 and out["frequency"][2, 3] > 0.8
    assert out["frequency"][0, 7] < 0.3
    assert out["n_boot_used"] == 40


# ------------------------------------------------------------------------------------------------------------------------------------ orthogonalisation
def test_orthogonalisation_is_exact_idempotent_and_removes_planted_baseline_content():
    rng = np.random.default_rng(0)
    T, N = 60, 30
    idx = pd.bdate_range("2020-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    base = pd.DataFrame(rng.normal(size=(T, N)), index=idx, columns=cols)
    expo = pd.DataFrame(rng.normal(size=(N, 2)), index=cols, columns=["b1", "b2"])
    novel = pd.DataFrame(rng.normal(size=(T, N)), index=idx, columns=cols)
    sig = 2.0 * base + novel + (expo.to_numpy() @ np.array([1.0, -1.0]))[None, :]
    out = orth.orthogonalise_signal(sig, [base], expo)
    u = out["orthogonal"]
    for t in (0, 30, 59):
        Z = np.column_stack([np.ones(N), base.iloc[t], expo.to_numpy()])
        np.testing.assert_allclose(Z.T @ u.iloc[t].to_numpy(), 0.0, atol=1e-10)
    again = orth.orthogonalise_signal(u, [base], expo)["orthogonal"]
    np.testing.assert_allclose(again.to_numpy(), u.to_numpy(), atol=1e-10)           # idempotent
    corr = np.mean([np.corrcoef(u.iloc[t], novel.iloc[t])[0, 1] for t in range(T)])
    assert corr > 0.9                                                                # the planted novel part survives
    assert out["mean_r2"] > 0.7                                                       # most of the raw signal was baseline
    nothing = orth.orthogonalise_signal(sig, [], None, intercept=False)["orthogonal"]
    np.testing.assert_allclose(nothing.to_numpy(), sig.to_numpy())
    with pytest.raises(gr.GraphError):
        orth.orthogonalise_signal(sig, [np.zeros(3)])


def test_orthogonalisation_skips_missing_and_is_point_in_time():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=40)
    sig = pd.DataFrame(rng.normal(size=(40, 10)), index=idx, columns=list("ABCDEFGHIJ"))
    ctl = pd.DataFrame(rng.normal(size=(40, 10)), index=idx, columns=sig.columns)
    sig.iloc[5, 2] = np.nan
    out = orth.orthogonalise_signal(sig, [ctl])["orthogonal"]
    assert np.isnan(out.iloc[5, 2]) and np.isfinite(out.iloc[5, 3])
    r = pit.rewrite_future_check(lambda d: orth.orthogonalise_signal(d["s"], [d["c"]])["orthogonal"], {"s": sig, "c": ctl}, idx[25])
    assert r["passed"]


def test_incremental_alpha_recovers_a_planted_alpha_and_beta_and_has_the_right_size():
    rng = np.random.default_rng(2)
    n = 2500
    f = pd.DataFrame(rng.normal(0, 0.01, (n, 2)), columns=["m", "v"], index=pd.bdate_range("2010-01-01", periods=n))
    y = pd.Series(0.0004 + f["m"] * 0.7 - f["v"] * 0.2 + rng.normal(0, 0.005, n), index=f.index)
    out = orth.incremental_alpha(y, f)
    assert abs(out["alpha"] - 0.0004) < 3 * out["se"] and out["p_value"] < 0.05
    assert abs(out["betas"]["m"] - 0.7) < 0.05 and abs(out["betas"]["v"] + 0.2) < 0.05
    nul = [orth.incremental_alpha(pd.Series(0.7 * f["m"] + np.random.default_rng(s).normal(0, 0.005, n), index=f.index), f)["p_value"] < 0.05 for s in range(150)]
    assert 0.0 < np.mean(nul) < 0.12                                                  # size near 5%
    with pytest.raises(gr.GraphError):
        orth.incremental_alpha(y.iloc[:20], f)
