"""Graph neural layers (S07.0.11-S07.0.14: formulas, permutation equivariance, causality, gradients, training on a simulated task with a known mechanism) and the sector / fundamental-similarity /
supply-chain networks (S07.0.15-S07.0.17)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.network import gnn
from src.network import graphs as gr
from src.network import similarity as sm

torch.set_num_threads(1)


def _adj(n=7, seed=0, p=0.4):
    rng = np.random.default_rng(seed)
    a = np.triu(rng.uniform(size=(n, n)) < p, 1)
    return (a | a.T).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------------------------ GCN / GAT
def test_gcn_normalisation_hand_example():
    A = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]])
    out = gnn.gcn_normalise(A)
    d = np.array([2.0, 3.0, 2.0])
    expected = (A.numpy() + np.eye(3)) / np.sqrt(np.outer(d, d))
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6)
    np.testing.assert_allclose(out.numpy(), out.numpy().T, atol=1e-7)


def test_gcn_layer_equals_the_dense_formula_and_is_permutation_equivariant():
    torch.manual_seed(0)
    A = torch.tensor(_adj())
    X = torch.randn(3, 7, 4)
    layer = gnn.GCNLayer(4, 5)
    out = layer(X, A)
    ref = np.maximum(gnn.gcn_normalise(A).numpy() @ (X.numpy() @ layer.lin.weight.detach().numpy().T) + layer.bias.detach().numpy(), 0.0)
    np.testing.assert_allclose(out.detach().numpy(), ref, rtol=1e-5, atol=1e-6)
    P = torch.eye(7)[torch.randperm(7)]
    out_p = layer(X @ P.T if False else torch.einsum("ij,bjf->bif", P, X), P @ A @ P.T)
    np.testing.assert_allclose(out_p.detach().numpy(), torch.einsum("ij,bjf->bif", P, out).detach().numpy(), atol=1e-6)


def test_gcn_gradient_check_in_double_precision():
    torch.manual_seed(1)
    layer = gnn.GCNLayer(3, 2, activation=False).double()
    A = torch.tensor(_adj(5), dtype=torch.float64)
    X = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: layer(x, A), (X,), eps=1e-6, atol=1e-5)


def test_gat_attention_is_a_distribution_over_the_neighbourhood_and_uniform_when_scores_are_zero():
    torch.manual_seed(2)
    A = torch.tensor(_adj(6, seed=3))
    X = torch.randn(2, 6, 4)
    layer = gnn.GATLayer(4, 6, heads=3)
    alpha = layer.attention(X, A)                                          # (B, heads, N, N)
    np.testing.assert_allclose(alpha.sum(-1).detach().numpy(), 1.0, atol=1e-6)
    allowed = ((A + torch.eye(6)) > 0).numpy()
    assert (alpha.detach().numpy()[:, :, ~allowed] == 0).all()
    with torch.no_grad():
        layer.a_src.zero_()
        layer.a_dst.zero_()
    out = layer(X, A)
    Wh = layer.lin(X).view(2, 6, 3, 2)
    for i in range(6):
        nb = np.flatnonzero(allowed[i])
        mean = Wh[:, nb].mean(dim=1).reshape(2, 6) + layer.bias
        np.testing.assert_allclose(out[:, i].detach().numpy(), torch.nn.functional.elu(mean).detach().numpy(), atol=1e-6)


def test_gat_matches_a_hand_loop_and_is_permutation_equivariant():
    torch.manual_seed(3)
    A = torch.tensor(_adj(5, seed=5))
    X = torch.randn(1, 5, 3)
    layer = gnn.GATLayer(3, 4, heads=2, activation=False)
    out = layer(X, A)[0].detach().numpy()
    Wh = (X[0] @ layer.lin.weight.T).view(5, 2, 2).detach().numpy()
    a_s, a_d = layer.a_src.detach().numpy(), layer.a_dst.detach().numpy()
    ref = np.zeros((5, 2, 2))
    for h in range(2):
        for i in range(5):
            nb = [j for j in range(5) if A[i, j] > 0 or j == i]
            e = np.array([np.where((v := Wh[i, h] @ a_s[h] + Wh[j, h] @ a_d[h]) > 0, v, 0.2 * v) for j in nb])
            w = np.exp(e - e.max())
            w /= w.sum()
            ref[i, h] = sum(wj * Wh[j, h] for wj, j in zip(w, nb))
    np.testing.assert_allclose(out, ref.reshape(5, 4) + layer.bias.detach().numpy(), atol=1e-5)
    P = torch.eye(5)[torch.randperm(5)]
    out_p = layer(torch.einsum("ij,bjf->bif", P, X), P @ A @ P.T)
    np.testing.assert_allclose(out_p.detach().numpy(), torch.einsum("ij,bjf->bif", P, layer(X, A)).detach().numpy(), atol=1e-5)
    with pytest.raises(ValueError):
        gnn.GATLayer(3, 5, heads=2)


def test_node_models_are_permutation_equivariant_and_mlp_ignores_the_graph():
    torch.manual_seed(4)
    A = torch.tensor(_adj(6, seed=1))
    X = torch.randn(2, 6, 3)
    P = torch.eye(6)[torch.randperm(6)]
    for kind in ("gcn", "gat", "mlp"):
        m = gnn.NodeGNN(kind, 3, hidden=8, layers=2).eval()
        base = m(X, A)
        perm = m(torch.einsum("ij,bjf->bif", P, X), P @ A @ P.T)
        np.testing.assert_allclose(perm.detach().numpy(), (base @ P.T).detach().numpy(), atol=1e-5)
    mlp = gnn.NodeGNN("mlp", 3).eval()
    np.testing.assert_allclose(mlp(X, A).detach().numpy(), mlp(X, torch.zeros(6, 6)).detach().numpy())
    with pytest.raises(ValueError):
        gnn.NodeGNN("transformer", 3)


def test_temporal_gnn_is_causal_permutation_equivariant_and_uses_the_daily_graph():
    torch.manual_seed(5)
    L, N = 6, 5
    A = torch.stack([torch.tensor(_adj(N, seed=s)) for s in range(L)])
    X = torch.randn(2, L, N, 3)
    m = gnn.TemporalGNN(3, hidden=6).eval()
    h = m.hidden_states(X, A)
    X2 = X.clone()
    X2[:, 4:] = torch.randn_like(X2[:, 4:])
    A2 = A.clone()
    A2[4:] = torch.tensor(_adj(N, seed=99))
    h2 = m.hidden_states(X2, A2)
    np.testing.assert_allclose(h[:, :4].detach().numpy(), h2[:, :4].detach().numpy(), atol=1e-6)     # later inputs and later graphs do not change earlier states
    assert not np.allclose(h[:, 5].detach().numpy(), h2[:, 5].detach().numpy())
    P = torch.eye(N)[torch.randperm(N)]
    out = m(X, A)
    out_p = m(torch.einsum("ij,btjf->btif", P, X), P @ A @ P.T)
    np.testing.assert_allclose(out_p.detach().numpy(), (out @ P.T).detach().numpy(), atol=1e-5)
    assert m(X, A[0]).shape == (2, N)                                                                  # a static graph is accepted


def test_gnn_training_uses_the_true_graph_and_not_a_wrong_one_on_a_simulated_task():
    task = gnn.simulate_gnn_task(n_dates=700, n_assets=14, seed=1)
    X, y, A = task["X"], task["y"], task["A"]
    tr, te = slice(0, 500), slice(500, None)
    def r2(model, graph):
        p = gnn.predict(model, X[te], graph)
        return 1 - float(np.sum((y[te] - p) ** 2) / np.sum((y[te] - y[te].mean()) ** 2))
    scores = {}
    for kind, graph, name in (("mlp", A, "mlp"), ("gcn", A, "gcn_true"), ("gat", A, "gat_true"), ("gcn", _adj(14, seed=77).astype(float), "gcn_wrong")):
        m = gnn.NodeGNN(kind, 2, hidden=16, layers=2)
        losses = gnn.fit_node_regressor(m, X[tr], graph, y[tr], epochs=120, lr=0.01, seed=0)
        assert losses[-1] < losses[0]
        scores[name] = r2(m, graph)
    assert scores["gcn_true"] > scores["mlp"] + 0.12, scores
    assert scores["gat_true"] > scores["mlp"] + 0.08, scores
    assert scores["gcn_true"] > scores["gcn_wrong"] + 0.08, scores
    again = gnn.NodeGNN("gcn", 2, hidden=16, layers=2)
    gnn.fit_node_regressor(again, X[tr], A, y[tr], epochs=120, lr=0.01, seed=0)
    assert abs(r2(again, A) - scores["gcn_true"]) < 1e-6                                              # seeded: reproducible


def test_dynamic_embeddings_recover_a_planted_rotation_and_are_invariant_to_node_order():
    W = _adj(10, seed=2, p=0.5).astype(float)
    E = gnn.spectral_embedding(W, 3)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, -1.0]])
    Rm = gnn.procrustes_rotation(E @ R, E)
    np.testing.assert_allclose(E @ R @ Rm, E, atol=1e-10)
    stack = np.array([W, W, W])
    emb = gnn.dynamic_spectral_embeddings(stack, 3)
    np.testing.assert_allclose(emb[1], emb[0], atol=1e-8)
    np.testing.assert_allclose(emb[2], emb[0], atol=1e-8)
    perm = np.random.default_rng(0).permutation(10)
    d = lambda e: np.linalg.norm(e[:, None] - e[None], axis=-1)
    np.testing.assert_allclose(d(gnn.spectral_embedding(W[np.ix_(perm, perm)], 3)), d(E)[np.ix_(perm, perm)], atol=1e-8)
    other = np.array([W, _adj(10, seed=9, p=0.5).astype(float)])
    e2 = gnn.dynamic_spectral_embeddings(other, 3)
    assert np.linalg.norm(e2[1] - e2[0]) > 0.3


# ------------------------------------------------------------------------------------------------------------------------------------ labels and fundamentals
def test_label_graph_hand_example_and_missing_labels():
    levels = {"industry": {"A": "i1", "B": "i1", "C": "i2", "D": None}, "sector": {"A": "s1", "B": "s1", "C": "s1", "D": "s1"}}
    g = sm.label_graph(levels, ["A", "B", "C", "D"], [2.0, 1.0])
    assert g.weights[0, 1] == pytest.approx(1.0) and g.weights[0, 2] == pytest.approx(1 / 3) and g.weights[0, 3] == pytest.approx(1 / 3)
    assert not g.edges.diagonal().any() and g.n_edges == 6
    with pytest.raises(gr.GraphError):
        sm.label_graph({}, ["A"])
    with pytest.raises(gr.GraphError):
        sm.label_graph(levels, ["A", "B"], [1.0])


def test_the_platforms_etf_groups_make_a_network():
    levels = sm.etf_group_levels()
    assert "SPY" in levels["group"] and levels["group"]["SPY"] == levels["group"]["QQQ"]
    g = sm.label_graph(levels, sorted(levels["group"]), [1.0, 1.0])
    i = {n: k for k, n in enumerate(g.names)}
    assert g.weights[i["SPY"], i["QQQ"]] == 1.0                                                        # same group and asset class
    assert g.weights[i["SPY"], i["EFA"]] == 0.5                                                        # same asset class only
    assert g.weights[i["SPY"], i["GLD"]] == 0.0


def test_labels_as_of_uses_the_label_in_force():
    dated = pd.DataFrame({"asset": ["A", "A", "B"], "effective_from": pd.to_datetime(["2020-01-01", "2021-06-01", "2020-01-01"]), "label": ["tech", "health", "tech"]})
    assert sm.labels_as_of(dated, "2021-01-01")["A"] == "tech" and sm.labels_as_of(dated, "2021-07-01")["A"] == "health"
    assert "A" not in sm.labels_as_of(dated, "2019-01-01").index


def _long(n_assets=30, seed=0, clusters=3, metrics=6):
    rng = np.random.default_rng(seed)
    centre = rng.normal(0, 2, (clusters, metrics))
    cluster = np.arange(n_assets) % clusters
    rows = []
    for a in range(n_assets):
        for q in range(8):
            end = pd.Timestamp("2019-12-31") + pd.offsets.QuarterEnd(q)
            for m in range(metrics):
                rows.append({"security_id": a, "metric_code": f"m{m}", "value": centre[cluster[a], m] + rng.normal(0, 0.3), "period_end": end, "available_at": end + pd.Timedelta(days=45)})
    return pd.DataFrame(rows), cluster


def test_snapshot_from_long_is_point_in_time_and_takes_the_latest_period():
    long, _ = _long(6)
    day = pd.Timestamp("2020-06-30")
    snap = sm.snapshot_from_long(long, day)
    used = long[long["available_at"] <= day]
    for a, m in [(0, "m0"), (3, "m4")]:
        sub = used[(used.security_id == a) & (used.metric_code == m)].sort_values("period_end")
        assert snap.loc[a, m] == sub["value"].iloc[-1]
    future = long.copy()
    mask = future["available_at"] > day
    future.loc[mask, "value"] = 1e9                                                                    # rewrite everything not yet public
    pd.testing.assert_frame_equal(sm.snapshot_from_long(future, day), snap)
    with pytest.raises(gr.GraphError):
        sm.snapshot_from_long(long.drop(columns=["available_at"]), day)


def test_cosine_similarity_hand_example_with_missing_metrics():
    z = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [1.0, 2.0, 3.0], "c": [-1.0, -2.0, 1.0]}, index=["x", "y", "z"]).T
    S = sm.pairwise_similarity(z.T.T)                                                                  # rows x, y... transposed: assets are rows
    # asset 'a' = (1, 2, nan), 'b' = (1, 2, 3), 'c' = (-1, -2, 1): common metrics of a and b are the first two: identical direction
    assert S[0, 1] == pytest.approx(1.0)
    assert S[0, 2] == pytest.approx(-1.0)
    assert S[1, 2] == pytest.approx((-1 - 4 + 3) / (np.sqrt(14) * np.sqrt(6)))
    np.testing.assert_allclose(S, S.T)
    g = sm.pairwise_similarity(z, "gaussian")
    assert g[0, 1] == pytest.approx(1.0) and 0 < g[1, 2] < 1


def test_fundamental_similarity_graph_recovers_planted_clusters_and_the_series_is_point_in_time():
    long, cluster = _long(30, seed=1)
    snap = sm.snapshot_from_long(long, "2021-09-30")
    g = sm.fundamental_similarity_graph(snap, k=4)
    same = cluster[:, None] == cluster[None, :]
    edges = g.edges
    assert (edges & same).sum() / edges.sum() > 0.95
    names = list(range(30))
    dates = pd.to_datetime(["2020-06-30", "2020-12-31", "2021-06-30"])
    series = sm.fundamental_similarity_series(lambda d: sm.snapshot_from_long(long, d), dates, names, k=4)
    future = long.copy()
    future.loc[future["available_at"] > pd.Timestamp("2020-12-31"), "value"] = np.random.default_rng(0).normal(size=int((future["available_at"] > pd.Timestamp("2020-12-31")).sum())) * 5
    series2 = sm.fundamental_similarity_series(lambda d: sm.snapshot_from_long(future, d), dates, names, k=4)
    assert np.array_equal(series.graphs[0].weights, series2.graphs[0].weights) and np.array_equal(series.graphs[1].weights, series2.graphs[1].weights)
    assert not np.array_equal(series.graphs[2].weights, series2.graphs[2].weights)
    with pytest.raises(gr.GraphError):
        sm.fundamental_similarity_graph(snap.iloc[:2])


def test_supply_chain_needs_data_and_respects_disclosure_dates():
    with pytest.raises(sm.DataRequired, match="customer-supplier"):
        sm.supply_chain_series(None, ["A", "B"], pd.bdate_range("2020-01-01", periods=3))
    with pytest.raises(sm.DataRequired, match="disclosed_at"):
        sm.supply_chain_series(pd.DataFrame({"source": ["A"], "target": ["B"]}), ["A", "B"], pd.bdate_range("2020-01-01", periods=3))
    rel = pd.DataFrame({"source": ["A", "B"], "target": ["B", "C"], "weight": [0.3, 0.5], "disclosed_at": ["2020-01-03", "2020-01-02"], "ended_at": [None, "2020-01-06"]})
    dates = pd.bdate_range("2020-01-01", periods=6)
    s = sm.supply_chain_series(rel, ["A", "B", "C"], dates)
    assert s.graphs[0].n_edges == 0                                                                     # nothing disclosed on 1 Jan
    assert s.graphs[1].weights[1, 2] == 0.5 and s.graphs[1].weights[0, 1] == 0.0                        # B-C public on the 2nd, A-B not yet
    assert s.graphs[2].weights[0, 1] == 0.3
    assert s.graphs[5].weights[1, 2] == 0.0 and s.graphs[5].weights[0, 1] == 0.3                        # B-C ended on the 6th
