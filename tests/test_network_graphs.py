"""Residual networks (S07.0.03-S07.0.06, S07.0.05 verification of the existing graphical lasso, S07.0.22): FDR against statsmodels, partial correlation against OLS t-tests, glasso KKT and limits,
time-varying graphical lasso against independent solves, point-in-time proofs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from sklearn.covariance import graphical_lasso

from src.network import graphs as gr
from src.network import pit
from src.portfolio import cov_advanced as ca


def _chain_data(n=600, N=8, seed=0, rho=0.4):
    """Gaussian data whose precision matrix is tridiagonal (a path graph): conditional independence structure known exactly."""
    P = np.eye(N)
    for i in range(N - 1):
        P[i, i + 1] = P[i + 1, i] = -rho
    cov = np.linalg.inv(P)
    x = np.random.default_rng(seed).multivariate_normal(np.zeros(N), cov, size=n)
    return pd.DataFrame(x, index=pd.bdate_range("2019-01-01", periods=n), columns=[f"A{i}" for i in range(N)]), P


def test_bh_and_by_match_statsmodels_and_a_hand_example():
    from statsmodels.stats.multitest import multipletests

    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert gr.benjamini_hochberg(p, 0.05).sum() == 2                                    # hand: thresholds q k / m = .005, .01, .015, ...: p(2) = .008 <= .01, p(3) = .039 > .015
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = np.r_[rng.uniform(0, 1e-3, 15), rng.uniform(0, 1, 60)]
        for dep in ("bh", "by"):
            ref = multipletests(p, alpha=0.05, method="fdr_bh" if dep == "bh" else "fdr_by")[0]
            assert np.array_equal(gr.benjamini_hochberg(p, 0.05, dep), ref)
    nan = np.array([0.001, np.nan, 0.5])
    assert gr.benjamini_hochberg(nan, 0.05).tolist() == [True, False, False]
    with pytest.raises(gr.GraphError):
        gr.benjamini_hochberg(p, 1.5)


def test_fdr_of_the_correlation_graph_on_independent_data_by_simulation():
    """Under independence the share of windows with any false edge is about the level for BH (it controls FDR, which equals FWER under the complete null)."""
    hits = 0
    reps = 200
    for s in range(reps):
        x = np.random.default_rng(s).normal(size=(200, 10))
        hits += gr.correlation_graph(x, q=0.05).n_edges > 0
    p = hits / reps
    lo, hi = sps.beta.ppf([0.0005, 0.9995], hits + 0.5, reps - hits + 0.5)           # generous interval around the observed rate
    assert p <= 0.12 and lo < 0.05 < hi + 0.03, p


def test_partial_correlation_equals_ols_t_test_of_the_regression_on_all_others():
    import statsmodels.api as sm

    x, _ = _chain_data(n=300, N=6, seed=3)
    g = gr.partial_correlation_graph(x.to_numpy(), list(x.columns), method="ols", q=0.05, min_abs=0.0)
    a = x.to_numpy()
    for i, j in [(0, 1), (0, 3), (2, 3), (4, 5)]:
        others = [k for k in range(6) if k != i]
        fit = sm.OLS(a[:, i], sm.add_constant(a[:, others])).fit()
        pos = 1 + others.index(j)
        np.testing.assert_allclose(g.pvalues[i, j], fit.pvalues[pos], rtol=1e-8)
        # partial correlation from the t statistic: r = t / sqrt(t^2 + df)
        t = fit.tvalues[pos]
        np.testing.assert_allclose(abs(g.signed[i, j]) if g.edges[i, j] else abs(t / np.sqrt(t ** 2 + fit.df_resid)), abs(t / np.sqrt(t ** 2 + fit.df_resid)), rtol=1e-8)
    np.testing.assert_allclose(np.diag(np.linalg.inv(np.corrcoef(a, rowvar=False))) > 0, True)


def test_partial_ols_recovers_a_planted_chain_and_marginal_correlation_does_not():
    x, P = _chain_data(n=3000, N=8, seed=1, rho=0.4)
    truth = (np.abs(P) > 0) & ~np.eye(8, dtype=bool)
    part = gr.partial_correlation_graph(x.to_numpy(), list(x.columns), method="ols", q=0.01, fdr="by", min_abs=0.0)
    assert np.array_equal(part.edges, truth)                                            # exactly the chain
    marg = gr.correlation_graph(x.to_numpy(), list(x.columns), q=0.01)
    assert marg.n_edges > part.n_edges                                                  # the marginal network adds the indirect links 0-2, 0-3 ...
    assert marg.edges[0, 2] and not part.edges[0, 2]


def test_partial_correlation_needs_enough_rows_and_validates_method():
    x = np.random.default_rng(0).normal(size=(50, 45))
    with pytest.raises(gr.GraphError, match="more rows"):
        gr.partial_correlation_graph(x, method="ols")
    with pytest.raises(gr.GraphError):
        gr.partial_correlation_graph(x, method="bayes")
    g = gr.partial_correlation_graph(np.random.default_rng(1).normal(size=(60, 40)), method="ledoit_wolf", min_abs=0.3)     # T < N is fine for shrinkage
    assert g.n_edges == 0 or g.weights.max() >= 0.3


def test_glasso_graph_satisfies_the_kkt_conditions_and_the_limits_of_alpha():
    x, P = _chain_data(n=800, N=7, seed=2)
    S = np.corrcoef(x.to_numpy(), rowvar=False)
    alpha = 0.05
    g = gr.partial_correlation_graph(x.to_numpy(), list(x.columns), method="glasso", alpha=alpha)
    kkt = ca.glasso_kkt_residual(np.linalg.inv(g.precision), S, alpha, precision=g.precision)
    assert kkt["diagonal_violation"] < 1e-4 and kkt["nonzero_stationarity"] < 1e-3 and kkt["zero_subgradient"] < 1e-3
    none = gr.partial_correlation_graph(x.to_numpy(), method="glasso", alpha=0.99)
    assert none.n_edges == 0
    dense = gr.partial_correlation_graph(x.to_numpy(), method="glasso", alpha=1e-6)
    np.testing.assert_allclose(dense.precision, np.linalg.inv(S), rtol=2e-3, atol=2e-3)         # alpha -> 0 gives the inverse sample correlation
    # monotone sparsity: more penalty, fewer edges
    counts = [gr.partial_correlation_graph(x.to_numpy(), method="glasso", alpha=a).n_edges for a in (0.01, 0.05, 0.15, 0.4)]
    assert counts == sorted(counts, reverse=True)


def test_glasso_stability_recovers_the_chain_with_few_false_edges():
    x, P = _chain_data(n=600, N=8, seed=4)
    truth = (np.abs(P) > 0) & ~np.eye(8, dtype=bool)
    g = gr.partial_correlation_graph(x.to_numpy(), list(x.columns), method="glasso_stable", alpha=0.08, threshold=0.8, n_subsamples=30, seed=1)
    tp = (g.edges & truth).sum() / 2
    fp = (g.edges & ~truth).sum() / 2
    assert tp >= 6 and fp <= 1, (tp, fp)
    assert "expected_false_edges_bound" in g.info


def test_tvgl_with_no_fusion_equals_independent_glasso_per_block():
    rng = np.random.default_rng(0)
    N, T, n = 6, 3, 80
    S = []
    for _ in range(T):
        a = rng.normal(size=(n, N)) @ rng.normal(size=(N, N)) * 0.3 + rng.normal(size=(n, N))
        z = (a - a.mean(0)) / a.std(0, ddof=1)
        S.append(np.corrcoef(z, rowvar=False))
    lam = 0.08
    res = gr.tvgl(np.array(S), np.full(T, float(n)), lam * n, 0.0, rho=1.0, max_iter=4000, tol=1e-9)
    assert res["converged"]
    for t in range(T):
        _, P = graphical_lasso(S[t], alpha=lam, max_iter=500, tol=1e-9)
        np.testing.assert_allclose(res["theta"][t], P, atol=2e-3)


def test_tvgl_with_huge_fusion_equals_one_pooled_glasso_and_never_beats_the_optimum():
    rng = np.random.default_rng(1)
    N, T, n = 5, 4, 100
    S = []
    for _ in range(T):
        a = rng.normal(size=(n, N)) + rng.normal(size=(n, 1))
        z = (a - a.mean(0)) / a.std(0, ddof=1)
        S.append(np.corrcoef(z, rowvar=False))
    lam = 0.05
    res = gr.tvgl(np.array(S), np.full(T, float(n)), lam * n, 1e4, rho=1.0, max_iter=6000, tol=1e-9)
    th = res["theta"]
    assert np.abs(th - th[0]).max() < 1e-4                                             # all blocks identical
    _, Pp = graphical_lasso(np.mean(S, axis=0), alpha=lam, max_iter=500, tol=1e-9)
    np.testing.assert_allclose(th[0], Pp, atol=3e-3)
    # the ADMM objective at its answer is no worse than at perturbed feasible points
    base = gr.tvgl_objective(th, np.array(S), np.full(T, float(n)), lam * n, 1e4)
    for s in range(5):
        pert = th + 1e-3 * np.random.default_rng(s).normal(size=th.shape) * 0.1
        pert = (pert + np.transpose(pert, (0, 2, 1))) / 2
        assert gr.tvgl_objective(pert, np.array(S), np.full(T, float(n)), lam * n, 1e4) >= base - 1e-6


def test_tvgl_fusion_makes_graphs_more_stable_over_time_than_independent_fits():
    rng = np.random.default_rng(5)
    N, blocks, block = 10, 8, 60
    P = np.eye(N)
    for i in range(N - 1):
        P[i, i + 1] = P[i + 1, i] = -0.35
    cov = np.linalg.inv(P)
    x = pd.DataFrame(rng.multivariate_normal(np.zeros(N), cov, size=blocks * block), index=pd.bdate_range("2020-01-01", periods=blocks * block))
    free = gr.tvgl_graphs(x, block=block, lam=0.08, beta=0.0, max_iter=3000)
    fused = gr.tvgl_graphs(x, block=block, lam=0.08, beta=0.5, max_iter=3000)
    def flips(out):
        e = np.array([g.edges for g in out["graphs"]])
        return int((e[1:] != e[:-1]).sum())
    assert flips(fused) < flips(free)
    assert fused["kind"].startswith("smoother")


def test_dynamic_graphs_and_tvgl_filtered_are_point_in_time():
    x, _ = _chain_data(n=360, N=6, seed=6)
    cut = x.index[250]
    def build(d):
        gs = gr.dynamic_graphs(d, gr.correlation_builder(q=0.05), window=60, step=5)
        return {"dates": gs.dates, "values": gs.weight_stack()}
    assert pit.rewrite_future_check(build, x, cut)["passed"]
    def build_p(d):
        gs = gr.dynamic_graphs(d, gr.partial_builder(method="ols", q=0.05), window=80, step=7)
        return {"dates": gs.dates, "values": gs.weight_stack()}
    assert pit.rewrite_future_check(build_p, x, cut)["passed"]
    def build_t(d):
        gs = gr.tvgl_filtered_graphs(d, block=40, lam=0.05, beta=0.2, lookback_blocks=3, max_iter=300)
        return {"dates": gs.dates, "values": np.array([g.weights for g in gs.graphs])}
    assert pit.rewrite_future_check(build_t, x, x.index[239])["passed"]
    # the smoother is NOT point in time: the same audit must fail for it
    def smoother(d):
        out = gr.tvgl_graphs(d, block=40, lam=0.05, beta=0.5, max_iter=300)
        return {"dates": out["dates"], "values": np.array([g.weights for g in out["graphs"]])}
    assert not pit.rewrite_future_check(smoother, x, x.index[159])["passed"]


def test_graph_series_at_never_returns_a_later_graph():
    x, _ = _chain_data(n=200, N=5, seed=7)
    gs = gr.dynamic_graphs(x, gr.correlation_builder(), window=50, step=10)
    assert gs.at(x.index[10]) is None
    g = gs.at(gs.dates[3] + pd.Timedelta(days=1))
    assert g is gs.graphs[3]
    assert gs.at(gs.dates[3]) is gs.graphs[3]


def test_ewma_graph_effective_sample_size_and_unusable_columns():
    a = np.random.default_rng(0).normal(size=(120, 5))
    a[:, 4] = 1.0                                                                       # constant column: isolated, not an error
    g = gr.correlation_graph(a, halflife=30)
    assert g.n_obs < 120 and g.edges[4].sum() == 0 and g.info["n_nodes_used"] == 4
    a[3, 0] = np.nan
    assert gr.correlation_graph(a).info["n_nodes_used"] == 3
