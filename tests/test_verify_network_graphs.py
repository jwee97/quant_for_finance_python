"""INDEPENDENT verification of section 7 networks (S07.0.03-S07.0.06): correlation / partial-correlation graphs, graphical lasso, stability selection, time-varying graphical lasso, dynamic graphs.

References are my own formulas (Fisher z, precision-matrix algebra, KKT conditions) and standard libraries (statsmodels, scipy, scikit-learn); the audit that later blocks are not read is my own perturbation.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps
from sklearn.covariance import GraphicalLasso, LedoitWolf, graphical_lasso
from statsmodels.stats.multitest import multipletests

from src.network import graphs as gr
from src.network import sim

warnings.filterwarnings("ignore")


def _panel(seed=0, n=500, N=8, density=0.25, strength=0.6):
    s = sim.simulate_network_panel(n_obs=n, n_assets=N, n_factors=0, density=density, strength=strength, seed=seed)
    return s["returns"], s


def _wilson(k, n, z=2.576):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------------------------------------------------------------------- FDR helper
@pytest.mark.parametrize("dep", ["bh", "by"])
def test_benjamini_hochberg_equals_statsmodels_on_random_inputs_including_ties_and_nans(dep):
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = int(rng.integers(1, 60))
        p = np.where(rng.uniform(size=m) < 0.4, rng.uniform(0, 0.02, m), rng.uniform(size=m))
        if rng.uniform() < 0.3:
            p = np.round(p, 3)                                                           # ties
        q = float(rng.choice([0.01, 0.05, 0.1, 0.2]))
        ref = multipletests(p, alpha=q, method="fdr_bh" if dep == "bh" else "fdr_by")[0]
        np.testing.assert_array_equal(gr.benjamini_hochberg(p, q, dep), ref)
    p = np.array([0.001, np.nan, 0.5, 0.002])
    got = gr.benjamini_hochberg(p, 0.05)
    assert not got[1] and got[0] and got[3]


# ---------------------------------------------------------------------------------------------------------------------------- correlation graph
def test_correlation_graph_equals_fisher_z_plus_bh_written_independently():
    x, _ = _panel(1, n=300, N=10)
    a = x.to_numpy()
    g = gr.correlation_graph(a, q=0.1, fdr="bh")
    C = np.corrcoef(a, rowvar=False)
    iu = np.triu_indices(10, 1)
    z = np.arctanh(C[iu]) * np.sqrt(300 - 3)
    p = 2 * sps.norm.sf(np.abs(z))
    ref = multipletests(p, alpha=0.1, method="fdr_bh")[0]
    np.testing.assert_array_equal(g.edges[iu], ref)
    np.testing.assert_allclose(g.pvalues[iu], p, atol=1e-12)
    np.testing.assert_allclose(g.signed[iu][ref], C[iu][ref])
    assert np.array_equal(g.edges, g.edges.T) and not g.edges.diagonal().any()


def test_ewma_correlation_uses_the_effective_sample_size_formula():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(200, 5))
    c, neff = gr.weighted_correlation(a, halflife=20)
    w = 0.5 ** (np.arange(199, -1, -1) / 20.0)
    w /= w.sum()
    mu = w @ a
    cov = (a - mu).T @ ((a - mu) * w[:, None])
    d = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(c, cov / np.outer(d, d), atol=1e-12)
    assert neff == pytest.approx(1 / np.sum(w ** 2))
    assert neff < 200 and neff > 20


def test_correlation_graph_false_discovery_rate_is_controlled_under_the_global_null_with_wilson_interval():
    """Independent noise, 10 assets: P(any edge) must not exceed q (BH under independence controls FDR = FWER under the complete null); Wilson upper bound is checked."""
    rng = np.random.default_rng(3)
    reps, q = 800, 0.05
    hits = 0
    for _ in range(reps):
        hits += gr.correlation_graph(rng.normal(size=(150, 10)), q=q, fdr="bh").n_edges > 0
    lo, hi = _wilson(hits, reps)
    assert lo < q < hi + 0.03 and hi < 0.09, (hits, lo, hi)                              # the nominal level is not exceeded
    # BY is more conservative still
    hits_by = sum(gr.correlation_graph(rng.normal(size=(150, 10)), q=q, fdr="by").n_edges > 0 for _ in range(300))
    assert hits_by / 300 < 0.05


def test_correlation_graph_recovers_a_chain_and_is_point_in_time_through_dynamic_graphs():
    x, s = _panel(4, n=400, N=8)
    series = gr.dynamic_graphs(x, gr.correlation_builder(q=0.05), window=120, step=7)
    cut = 250
    x2 = x.copy()
    x2.iloc[cut + 1:] = np.random.default_rng(9).normal(0, 0.05, x2.iloc[cut + 1:].shape)
    series2 = gr.dynamic_graphs(x2, gr.correlation_builder(q=0.05), window=120, step=7)
    k = int((series.dates <= x.index[cut]).sum())
    assert k > 10
    for g1, g2 in zip(series.graphs[:k], series2.graphs[:k]):
        assert np.array_equal(g1.edges, g2.edges) and np.array_equal(g1.weights, g2.weights)
    # GraphSeries.at never returns a graph stamped later
    for d in x.index[130:400:13]:
        g = series.at(d)
        pos = [id(h) for h in series.graphs].index(id(g))
        assert series.dates[pos] <= d and (pos + 1 == len(series.graphs) or series.dates[pos + 1] > d)
    assert series.at(x.index[5]) is None


# ---------------------------------------------------------------------------------------------------------------------------- partial correlation
def test_partial_correlation_ols_equals_precision_formula_and_regression_t_statistics():
    x, _ = _panel(5, n=400, N=7)
    a = x.to_numpy()
    g = gr.partial_correlation_graph(a, method="ols", q=0.05, min_abs=0.0)
    S = np.cov(a, rowvar=False)
    P = np.linalg.inv(S)
    pc = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
    np.fill_diagonal(pc, 1.0)
    # the stored precision is of the standardised window: partial correlations are scale invariant
    d = np.sqrt(np.diag(g.precision))
    pcg = -g.precision / np.outer(d, d)
    np.fill_diagonal(pcg, 1.0)
    np.testing.assert_allclose(pcg, pc, atol=1e-9)
    # t statistic of partial correlation == t statistic of the coefficient of j in the OLS regression of i on all others
    i, j = 0, 3
    others = [k for k in range(7) if k != i]
    fit = sm.OLS(a[:, i], sm.add_constant(a[:, others])).fit()
    t_reg = fit.tvalues[1 + others.index(j)]
    r = pc[i, j]
    t_pc = r * np.sqrt((400 - 7) / (1 - r ** 2))
    assert t_pc == pytest.approx(t_reg, rel=1e-8)
    assert g.pvalues[i, j] == pytest.approx(fit.pvalues[1 + others.index(j)], rel=1e-6)
    iu = np.triu_indices(7, 1)
    ref = multipletests(g.pvalues[iu], alpha=0.05, method="fdr_bh")[0]
    np.testing.assert_array_equal(g.edges[iu], ref)


def test_ols_partial_graph_recovers_planted_chain_while_marginal_graph_adds_indirect_links():
    n = 3000
    rng = np.random.default_rng(6)
    e = rng.normal(size=(n, 5))
    x = np.zeros((n, 5))
    x[:, 0] = e[:, 0]
    for k in range(1, 5):
        x[:, k] = 0.8 * x[:, k - 1] + e[:, k]
    gp = gr.partial_correlation_graph(x, method="ols", q=0.01, min_abs=0.0)
    chain = np.zeros((5, 5), bool)
    for k in range(4):
        chain[k, k + 1] = chain[k + 1, k] = True
    assert np.array_equal(gp.edges, chain)
    gm = gr.correlation_graph(x, q=0.01)
    assert gm.n_edges == 10                                                              # every pair correlated marginally


def test_ledoit_wolf_partial_correlation_matches_sklearn_inverse():
    x, _ = _panel(7, n=300, N=8)
    a = x.to_numpy()
    z = (a - a.mean(0)) / a.std(0, ddof=1)
    P = np.linalg.inv(LedoitWolf().fit(z).covariance_)
    d = np.sqrt(np.diag(P))
    pc = -P / np.outer(d, d)
    g = gr.partial_correlation_graph(a, method="ledoit_wolf", min_abs=0.12)
    iu = np.triu_indices(8, 1)
    np.testing.assert_array_equal(g.edges[iu], np.abs(pc[iu]) >= 0.12)


def test_ols_refuses_singular_and_underdetermined_windows_with_graph_error_not_garbage():
    rng = np.random.default_rng(8)
    z = rng.normal(size=(60, 6))
    z[:, 5] = z[:, 0] + z[:, 1]                                                           # exact linear dependence
    with pytest.raises(gr.GraphError):
        gr.partial_correlation_graph(z, method="ols")
    with pytest.raises(gr.GraphError):
        gr.partial_correlation_graph(rng.normal(size=(45, 45)), method="ols", min_obs=40)
    with pytest.raises(gr.GraphError):
        gr.partial_correlation_graph(rng.normal(size=(100, 2)), method="ols")


def test_constant_and_nan_columns_become_isolated_nodes_not_errors():
    rng = np.random.default_rng(9)
    a = rng.normal(size=(200, 7))
    a[:, 2] = 0.5
    a[10, 4] = np.nan
    for method in ("ols", "ledoit_wolf"):
        g = gr.partial_correlation_graph(a, method=method, min_abs=0.0)
        assert not g.edges[2].any() and not g.edges[:, 2].any() and not g.edges[4].any() and g.info["n_nodes_used"] == 5
    c = gr.correlation_graph(a)
    assert not c.edges[2].any()


# ---------------------------------------------------------------------------------------------------------------------------- graphical lasso
def test_glasso_graph_satisfies_kkt_and_equals_sklearn_and_limits():
    x, _ = _panel(10, n=600, N=8)
    a = x.to_numpy()
    z = (a - a.mean(0)) / a.std(0, ddof=1)
    S = np.corrcoef(z, rowvar=False)
    for alpha in (0.02, 0.1, 0.3):
        g = gr.partial_correlation_graph(a, method="glasso", alpha=alpha)
        _, ref = graphical_lasso(S, alpha=alpha, max_iter=500)
        np.testing.assert_allclose(g.precision, ref, atol=1e-8)
        # KKT written by me (penalty on off-diagonal entries only, hence Sigma_ii = S_ii)
        Sig = np.linalg.inv(g.precision)
        off = ~np.eye(8, dtype=bool)
        nz = (np.abs(g.precision) > 1e-8) & off
        assert np.abs((Sig - S)[nz] - alpha * np.sign(g.precision[nz])).max() < 2e-3
        zero = off & ~nz
        assert (np.abs((Sig - S)[zero]) <= alpha + 2e-3).all()
        assert np.abs(np.diag(Sig) - np.diag(S)).max() < 2e-3
    # monotone: more penalty -> no more edges
    counts = [gr.partial_correlation_graph(a, method="glasso", alpha=al).n_edges for al in (0.01, 0.05, 0.1, 0.2, 0.4, 0.8)]
    assert counts == sorted(counts, reverse=True) and counts[-1] == 0
    # alpha -> 0 : inverse of the sample correlation matrix
    tiny = gr.partial_correlation_graph(a, method="glasso", alpha=1e-6)
    np.testing.assert_allclose(tiny.precision, np.linalg.inv(S), rtol=2e-3, atol=2e-3)


def test_stability_selection_frequencies_are_valid_reproducible_and_recover_a_chain():
    n = 800
    rng = np.random.default_rng(11)
    e = rng.normal(size=(n, 6))
    x = np.zeros((n, 6))
    x[:, 0] = e[:, 0]
    for k in range(1, 6):
        x[:, k] = 0.7 * x[:, k - 1] + e[:, k]
    g1 = gr.partial_correlation_graph(x, method="glasso_stable", alpha=0.08, threshold=0.8, n_subsamples=40, seed=3)
    g2 = gr.partial_correlation_graph(x, method="glasso_stable", alpha=0.08, threshold=0.8, n_subsamples=40, seed=3)
    f = g1.info["selection_frequency"]
    assert np.array_equal(g1.edges, g2.edges) and np.allclose(f, g2.info["selection_frequency"])
    assert f.min() >= 0 and f.max() <= 1 and np.allclose(f, f.T)
    # independent re-computation of the frequency of one chain edge by plain subsampling of the documented procedure
    zs = (x - x.mean(0)) / x.std(0, ddof=1)
    rr = np.random.default_rng(3)
    cnt, m = 0, 0
    for _ in range(40):
        idx = rr.choice(n, size=n // 2, replace=False)
        p = GraphicalLasso(alpha=0.08, max_iter=200).fit(zs[idx]).precision_
        cnt += abs(p[0, 1]) > 1e-8
        m += 1
    assert f[0, 1] == pytest.approx(cnt / m)
    chain = np.zeros((6, 6), bool)
    for k in range(5):
        chain[k, k + 1] = chain[k + 1, k] = True
    assert (g1.edges & chain).sum() >= 8 and (g1.edges & ~chain).sum() <= 2


# ---------------------------------------------------------------------------------------------------------------------------- time-varying graphical lasso
def _blocks(seed=0, T=4, N=6, block=120, change_at=None):
    rng = np.random.default_rng(seed)
    out = []
    for t in range(T):
        adj = np.zeros((N, N), bool)
        for k in range(N - 1):
            adj[k, k + 1] = adj[k + 1, k] = True
        if change_at is not None and t >= change_at:
            adj[0, 1] = adj[1, 0] = False
            adj[0, 5] = adj[5, 0] = True
        P = sim.precision_from_graph(adj, 0.6)
        out.append(rng.multivariate_normal(np.zeros(N), np.linalg.inv(P), size=block))
    return out


def _corr_stack(xs):
    return np.array([np.corrcoef((x - x.mean(0)) / x.std(0, ddof=1), rowvar=False) for x in xs])


def test_tvgl_without_fusion_equals_independent_sklearn_solves_and_infinite_fusion_equals_pooled_glasso():
    xs = _blocks(1)
    S = _corr_stack(xs)
    n = np.full(len(S), 120.0)
    lam = 0.08
    res = gr.tvgl(S, n, lam * 120, 0.0, max_iter=6000, tol=1e-9)
    assert res["converged"]
    for t in range(len(S)):
        _, ref = graphical_lasso(S[t], alpha=lam, max_iter=1000)
        np.testing.assert_allclose(res["theta"][t], ref, atol=2e-3)
    big = gr.tvgl(S, n, lam * 120, 1e6 * 120, max_iter=8000, tol=1e-9)
    for t in range(1, len(S)):
        np.testing.assert_allclose(big["theta"][t], big["theta"][0], atol=2e-3)
    _, pooled = graphical_lasso(S.mean(axis=0), alpha=lam, max_iter=1000)
    np.testing.assert_allclose(big["theta"][0], pooled, atol=3e-3)


def test_tvgl_solution_is_a_local_minimum_of_its_stated_objective():
    xs = _blocks(2, T=3, N=5)
    S = _corr_stack(xs)
    n = np.full(3, 120.0)
    lam, beta = 0.05 * 120, 0.1 * 120
    res = gr.tvgl(S, n, lam, beta, max_iter=8000, tol=1e-10)
    th = res["theta"]
    f0 = gr.tvgl_objective(th, S, n, lam, beta)
    rng = np.random.default_rng(0)
    worse = 0
    for _ in range(300):
        d = rng.normal(0, 1, th.shape) * 0.01
        d = (d + np.transpose(d, (0, 2, 1))) / 2
        f1 = gr.tvgl_objective(th + d, S, n, lam, beta)
        worse += f1 >= f0 - 1e-6
    assert worse == 300
    assert np.isfinite(f0)


def test_tvgl_fusion_reduces_edge_changes_across_blocks_in_a_stable_world():
    xs = _blocks(3, T=6, N=8, block=60)
    S = _corr_stack(xs)
    n = np.full(6, 60.0)
    flips = []
    for beta in (0.0, 0.3):
        th = gr.tvgl(S, n, 0.1 * 60, beta * 60, max_iter=3000, tol=1e-7)["theta"]
        E = (np.abs(th) > 1e-6) & ~np.eye(8, dtype=bool)
        flips.append(np.sum(E[1:] != E[:-1]))
    assert flips[1] < flips[0]


def test_filtered_tvgl_is_point_in_time_and_the_all_blocks_smoother_really_fails_the_audit():
    """My own perturbation of the future (not network.pit): rewrite every row after block 3 and look at the graph stamped at the end of block 3."""
    xs = _blocks(4, T=7, N=6, block=40)
    X = pd.DataFrame(np.vstack(xs), index=pd.bdate_range("2020-01-01", periods=7 * 40), columns=list("abcdef"))
    cut_block = 3
    cut = (cut_block + 1) * 40                                                            # rows [0, cut) are known at the end of block 3
    X2 = X.copy()
    X2.iloc[cut:] = np.random.default_rng(1).normal(0, 0.3, X2.iloc[cut:].shape)
    kw = dict(block=40, lam=0.08, beta=0.3, max_iter=1500, tol=1e-8)
    f1, f2 = gr.tvgl_filtered_graphs(X, **kw), gr.tvgl_filtered_graphs(X2, **kw)
    for g1, g2, d in zip(f1.graphs, f2.graphs, f1.dates):
        if d < X.index[cut]:
            np.testing.assert_array_equal(g1.precision, g2.precision)                     # identical, not merely close
    k = int((f1.dates < X.index[cut]).sum())
    assert k == cut_block                                                                 # graphs for blocks 1..3 exist before the cut
    assert not np.allclose(f1.graphs[k].precision, f2.graphs[k].precision)                # after the cut the data matter
    # the smoother changes graphs stamped BEFORE the cut when the future changes: it is not point in time
    s1, s2 = gr.tvgl_graphs(X, block=40, lam=0.08, beta=0.3), gr.tvgl_graphs(X2, block=40, lam=0.08, beta=0.3)
    diffs = [np.abs(s1["graphs"][b].precision - s2["graphs"][b].precision).max() for b in range(cut_block + 1)]
    assert max(diffs) > 1e-4
    assert "not point in time" in s1["kind"]


def test_tvgl_input_validation_and_nonconvergence_is_reported():
    S = _corr_stack(_blocks(5, T=3, N=5))
    with pytest.raises(gr.GraphError):
        gr.tvgl(S, np.full(3, 120.0), -1.0, 0.1)
    with pytest.raises(gr.GraphError):
        gr.tvgl(S, np.full(3, 120.0), 0.1, 0.1, rho=0.0)
    r = gr.tvgl(S, np.full(3, 120.0), 5.0, 5.0, max_iter=2)
    assert r["converged"] is False and r["iterations"] == 2
    with pytest.raises(gr.GraphError):
        gr.tvgl_graphs(pd.DataFrame(np.ones((50, 4))), block=40)                          # fewer than two blocks
