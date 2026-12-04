"""INDEPENDENT verification of the graph neural layers (S07.0.11-S07.0.14) and the sector / fundamental / supply-chain networks (S07.0.15-S07.0.17).

GCN / GAT references are hand-written dense or loop formulas (not the module's own functions); permutation equivariance and causality are checked by relabelling / rewriting inputs.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from src.network import gnn
from src.network import graphs as gr
from src.network import similarity as simi

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def _adj(n=7, seed=0, weighted=False):
    rng = np.random.default_rng(seed)
    a = np.triu(rng.uniform(size=(n, n)) < 0.4, 1).astype(float)
    if weighted:
        a = a * rng.uniform(0.2, 1.5, (n, n))
    return a + a.T


# ---------------------------------------------------------------------------------------------------------------------------- GCN
@pytest.mark.parametrize("weighted", [False, True])
def test_gcn_layer_equals_the_dense_kipf_welling_formula_and_passes_gradcheck(weighted):
    torch.manual_seed(0)
    A = _adj(7, 1, weighted)
    H = np.random.default_rng(2).normal(size=(7, 4))
    layer = gnn.GCNLayer(4, 5, activation=False)
    with torch.no_grad():
        layer.bias.copy_(torch.randn(5))
    out = layer(torch.tensor(H, dtype=torch.float64).float(), torch.tensor(A).float()).detach().numpy()
    At = A + np.eye(7)
    Dm = np.diag(At.sum(1) ** -0.5)
    W = layer.lin.weight.detach().numpy().T
    ref = Dm @ At @ Dm @ H @ W + layer.bias.detach().numpy()
    np.testing.assert_allclose(out, ref, atol=1e-5)
    # ReLU variant
    layer2 = gnn.GCNLayer(4, 5, activation=True)
    layer2.load_state_dict(layer.state_dict())
    np.testing.assert_allclose(layer2(torch.tensor(H).float(), torch.tensor(A).float()).detach().numpy(), np.maximum(ref, 0), atol=1e-5)
    # gradcheck in double precision
    ld = gnn.GCNLayer(3, 2).double()
    Hd = torch.tensor(np.random.default_rng(3).normal(size=(7, 3)), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda h: ld(h, torch.tensor(A, dtype=torch.float64)), (Hd,), eps=1e-6, atol=1e-5)


def test_gcn_normalisation_rows_for_isolated_nodes_and_batches():
    A = torch.zeros(4, 4)
    out = gnn.gcn_normalise(A)
    assert torch.allclose(out, torch.eye(4))                                                   # an isolated node keeps itself (self loop only)
    B = torch.tensor(np.stack([_adj(5, 1), _adj(5, 2)])).float()
    nb = gnn.gcn_normalise(B)
    assert torch.allclose(nb[1], gnn.gcn_normalise(B[1])) and nb.shape == (2, 5, 5)


# ---------------------------------------------------------------------------------------------------------------------------- GAT
def _gat_reference(layer, H, A):
    n = H.shape[0]
    Wh = (H @ layer.lin.weight.detach().numpy().T).reshape(n, layer.heads, layer.d)
    a_s, a_d = layer.a_src.detach().numpy(), layer.a_dst.detach().numpy()
    out = np.zeros((n, layer.heads, layer.d))
    for h in range(layer.heads):
        for i in range(n):
            nbr = [j for j in range(n) if j == i or A[i, j] > 0]
            e = np.array([(Wh[i, h] @ a_s[h]) + (Wh[j, h] @ a_d[h]) for j in nbr])
            e = np.where(e > 0, e, layer.slope * e)
            al = np.exp(e - e.max())
            al /= al.sum()
            out[i, h] = sum(a * Wh[j, h] for a, j in zip(al, nbr))
    return out.reshape(n, -1) + layer.bias.detach().numpy()


def test_gat_layer_equals_a_hand_written_loop_and_attention_rows_sum_to_one_on_the_neighbourhood():
    torch.manual_seed(1)
    A = _adj(8, 3)
    H = np.random.default_rng(4).normal(size=(8, 5)).astype(np.float32)
    layer = gnn.GATLayer(5, 6, heads=3, activation=False)
    with torch.no_grad():
        layer.bias.copy_(torch.randn(6))
        layer.a_src.mul_(10)
        layer.a_dst.mul_(10)                                                                    # make the attention non-uniform
    out = layer(torch.tensor(H), torch.tensor(A).float()).detach().numpy()
    np.testing.assert_allclose(out, _gat_reference(layer, H, A), atol=1e-5)
    att = layer.last_attention.numpy()
    assert att.shape == (3, 8, 8)
    np.testing.assert_allclose(att.sum(-1), 1.0, atol=1e-6)
    allowed = (A + np.eye(8)) > 0
    assert (att[:, ~allowed] == 0).all()
    assert att.std() > 0.05                                                                     # attention is not trivially uniform
    # a = 0: neighbourhood mean of Wh
    z = gnn.GATLayer(5, 6, heads=2, activation=False)
    with torch.no_grad():
        z.a_src.zero_()
        z.a_dst.zero_()
        z.bias.zero_()
    o = z(torch.tensor(H), torch.tensor(A).float()).detach().numpy()
    Wh = H @ z.lin.weight.detach().numpy().T
    M = (A + np.eye(8)) > 0
    np.testing.assert_allclose(o, (M / M.sum(1, keepdims=True)) @ Wh, atol=1e-5)
    with pytest.raises(ValueError):
        gnn.GATLayer(4, 5, heads=2)


def test_gat_isolated_node_attends_only_to_itself_and_batches_are_independent():
    layer = gnn.GATLayer(3, 4, heads=2, activation=False)
    A = torch.zeros(5, 5)
    A[0, 1] = A[1, 0] = 1
    H = torch.randn(5, 3)
    layer(H, A)
    att = layer.last_attention
    assert torch.allclose(att[:, 3, 3], torch.ones(2)) and torch.allclose(att[:, 2, 2], torch.ones(2))
    Hb = torch.randn(3, 5, 3)
    out = layer(Hb, A)
    for b in range(3):
        assert torch.allclose(out[b], layer(Hb[b], A), atol=1e-6)


# ---------------------------------------------------------------------------------------------------------------------------- equivariance, causality
@pytest.mark.parametrize("kind", ["gcn", "gat", "mlp"])
def test_node_networks_are_permutation_equivariant(kind):
    torch.manual_seed(2)
    net = gnn.NodeGNN(kind, 3, 8, 2, heads=2)
    n = 9
    A = torch.tensor(_adj(n, 5, weighted=True)).float()
    X = torch.randn(4, n, 3)
    perm = torch.randperm(n)
    out = net(X, A)
    out_p = net(X[:, perm], A[perm][:, perm])
    assert torch.allclose(out[:, perm], out_p, atol=1e-5)


def test_temporal_gnn_is_permutation_equivariant_and_causal_in_days():
    torch.manual_seed(3)
    net = gnn.TemporalGNN(3, 8)
    n, L = 7, 6
    A = torch.stack([torch.tensor(_adj(n, s)).float() for s in range(L)])
    X = torch.randn(2, L, n, 3)
    perm = torch.randperm(n)
    assert torch.allclose(net(X, A)[:, perm], net(X[:, :, perm], A[:, perm][:, :, perm]), atol=1e-5)
    h = net.hidden_states(X, A)
    X2, A2 = X.clone(), A.clone()
    X2[:, 4:] = torch.randn_like(X2[:, 4:])
    A2[4:] = torch.tensor(_adj(n, 99)).float()
    h2 = net.hidden_states(X2, A2)
    assert torch.allclose(h[:, :4], h2[:, :4], atol=1e-6) and not torch.allclose(h[:, 4:], h2[:, 4:])      # output on day t ignores days after t


def test_gnn_training_is_deterministic_for_a_seed_and_the_true_graph_beats_a_wrong_one_on_the_planted_task():
    task = gnn.simulate_gnn_task(500, 12, 0.25, 0.5, seed=1)
    X, y, A = task["X"], task["y"], task["A"]
    cut = 350
    rng = np.random.default_rng(5)
    wrong = np.triu(rng.uniform(size=A.shape) < 0.25, 1)
    wrong = (wrong | wrong.T).astype(float)
    res = {}
    for name, g in (("true", A), ("wrong", wrong)):
        torch.manual_seed(0)
        m1 = gnn.NodeGNN("gcn", 2, 12, 2)
        l1 = gnn.fit_node_regressor(m1, X[:cut], g, y[:cut], 60, 0.01, 1e-4, 0)
        p = gnn.predict(m1, X[cut:], g)
        res[name] = 1 - np.sum((y[cut:] - p) ** 2) / np.sum((y[cut:] - y[cut:].mean()) ** 2)
    assert res["true"] > res["wrong"] + 0.05 and res["true"] > 0.3, res


@pytest.mark.xfail(strict=True, reason="DEFECT (low/medium): fit_node_regressor(seed=s) is documented 'deterministic given the seed' but the seed is applied AFTER the model was constructed, so the initial weights come from the global torch RNG: two identical calls (same seed) give different losses; /api/network/gnn with a fixed seed is therefore not reproducible")
def test_fit_node_regressor_with_the_same_seed_is_reproducible_without_seeding_torch_globally():
    task = gnn.simulate_gnn_task(300, 10, 0.25, 0.5, seed=2)
    losses = []
    for k in range(2):
        torch.manual_seed(100 + k)                                                              # unrelated earlier use of torch's global generator (any other component)
        m = gnn.NodeGNN("gcn", 2, 8, 2)
        losses.append(gnn.fit_node_regressor(m, task["X"][:200], task["A"], task["y"][:200], 15, 0.01, 1e-4, 0))
    assert losses[0] == losses[1]


def test_fit_node_regressor_is_reproducible_when_torch_is_seeded_before_construction():
    task = gnn.simulate_gnn_task(300, 10, 0.25, 0.5, seed=2)
    losses = []
    for _ in range(2):
        torch.manual_seed(11)
        m = gnn.NodeGNN("gcn", 2, 8, 2)
        losses.append(gnn.fit_node_regressor(m, task["X"][:200], task["A"], task["y"][:200], 15, 0.01, 1e-4, 0))
    assert losses[0] == losses[1]


# ---------------------------------------------------------------------------------------------------------------------------- dynamic embeddings
def test_procrustes_recovers_an_exact_rotation_and_embeddings_are_aligned_over_time():
    rng = np.random.default_rng(6)
    E = rng.normal(size=(12, 3))
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R = gnn.procrustes_rotation(E @ Q, E)                                                       # source = E Q, target = E: R should undo Q
    np.testing.assert_allclose(E @ Q @ R, E, atol=1e-10)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    # identical graphs -> identical aligned embeddings, regardless of the arbitrary sign / rotation of each eigen-decomposition
    W = _adj(10, 7, weighted=True)
    emb = gnn.dynamic_spectral_embeddings(np.stack([W, W, W]), dim=3)
    np.testing.assert_allclose(emb[1], emb[0], atol=1e-8)
    np.testing.assert_allclose(emb[2], emb[0], atol=1e-8)
    # slowly drifting graph: consecutive aligned embeddings are close, unaligned ones may flip sign
    Ws = [W + 0.02 * t * _adj(10, 8, weighted=True) for t in range(6)]
    aligned = gnn.dynamic_spectral_embeddings(np.stack(Ws), dim=2)
    step = [np.linalg.norm(aligned[t + 1] - aligned[t]) for t in range(5)]
    assert max(step) < 0.35
    # uses graph t and earlier only
    Ws2 = Ws[:3] + [_adj(10, 50 + t, weighted=True) for t in range(3)]
    alt = gnn.dynamic_spectral_embeddings(np.stack(Ws2), dim=2)
    np.testing.assert_allclose(alt[:3], aligned[:3], atol=1e-10)


def test_spectral_embedding_is_permutation_equivariant_up_to_rotation():
    rng = np.random.default_rng(9)
    a = np.triu(rng.uniform(size=(9, 9)) < 0.8, 1) * rng.uniform(0.2, 1.5, (9, 9))               # connected, non-bipartite, non-degenerate leading spectrum
    W = a + a.T
    perm = np.random.default_rng(1).permutation(9)
    E, Ep = gnn.spectral_embedding(W, 2), gnn.spectral_embedding(W[np.ix_(perm, perm)], 2)
    R = gnn.procrustes_rotation(Ep, E[perm])
    np.testing.assert_allclose(Ep @ R, E[perm], atol=1e-8)


# ---------------------------------------------------------------------------------------------------------------------------- similarity networks
def test_label_graph_weights_are_the_weighted_share_of_shared_levels_and_missing_labels_never_match():
    levels = {"industry": {"a": "x", "b": "x", "c": "y", "d": None}, "sector": {"a": "s", "b": "s", "c": "s", "d": "t"}}
    g = simi.label_graph(levels, ["a", "b", "c", "d"])
    assert g.weights[0, 1] == 1.0 and g.weights[0, 2] == 0.5 and g.weights[0, 3] == 0.0 and g.weights[2, 3] == 0.0
    g2 = simi.label_graph(levels, ["a", "b", "c", "d"], [3.0, 1.0])
    assert g2.weights[0, 2] == pytest.approx(0.25)
    assert not g.edges.diagonal().any() and np.array_equal(g.edges, g.edges.T)
    with pytest.raises(gr.GraphError):
        simi.label_graph({})
    with pytest.raises(gr.GraphError):
        simi.label_graph(levels, None, [0.0, 0.0])


def test_labels_as_of_never_returns_a_label_effective_after_the_date():
    dated = pd.DataFrame({"asset": ["a", "a", "b"], "effective_from": pd.to_datetime(["2020-01-01", "2021-06-01", "2022-01-01"]), "label": ["old", "new", "z"]})
    s = simi.labels_as_of(dated, "2021-01-01")
    assert s["a"] == "old" and "b" not in s.index
    assert simi.labels_as_of(dated, "2021-06-01")["a"] == "new"


def _long(rows):
    return pd.DataFrame(rows, columns=["security_id", "metric_code", "value", "period_end", "available_at"]).assign(
        period_end=lambda d: pd.to_datetime(d["period_end"]), available_at=lambda d: pd.to_datetime(d["available_at"]))


def test_snapshot_from_long_uses_only_figures_public_on_the_day_and_latest_period():
    long = _long([("A", "pe", 10.0, "2020-12-31", "2021-02-15"), ("A", "pe", 12.0, "2021-03-31", "2021-05-10"), ("A", "pe", 99.0, "2020-12-31", "2021-09-01"),   # a later RESTATEMENT of the old period
                  ("B", "pe", 5.0, "2020-12-31", "2021-02-20")])
    assert simi.snapshot_from_long(long, "2021-03-01").loc["A", "pe"] == 10.0
    assert simi.snapshot_from_long(long, "2021-06-01").loc["A", "pe"] == 12.0                 # latest period, not the restated old one
    assert simi.snapshot_from_long(long, "2021-12-01").loc["A", "pe"] == 12.0
    assert "A" not in simi.snapshot_from_long(long, "2021-01-01").index
    # future perturbation: figures available after the day change nothing
    a = simi.snapshot_from_long(long, "2021-03-01")
    long2 = pd.concat([long, _long([("A", "pe", -5.0, "2021-12-31", "2022-02-01")])])
    pd.testing.assert_frame_equal(a, simi.snapshot_from_long(long2, "2021-03-01"))


@pytest.mark.xfail(strict=True, reason="DEFECT (low): snapshot_from_long uses groupby.last(), which takes the last NON-NULL value per column: when the newest period's value is missing (NaN) the OLDER period's value is returned silently, i.e. a stale figure is presented as the latest")
def test_snapshot_from_long_does_not_fall_back_to_an_older_period_when_the_latest_value_is_missing():
    long = _long([("A", "pe", 10.0, "2020-12-31", "2021-02-15"), ("A", "pe", np.nan, "2021-03-31", "2021-05-10"), ("B", "pe", 3.0, "2021-03-31", "2021-05-10")])
    snap = simi.snapshot_from_long(long, "2021-06-01")
    assert not (snap.loc["A", "pe"] == 10.0)


def test_cosine_similarity_over_common_metrics_equals_a_direct_loop_and_knn_graph_is_symmetric_and_recovers_clusters():
    rng = np.random.default_rng(1)
    z = pd.DataFrame(rng.normal(size=(8, 5)), index=list("abcdefgh"), columns=list("vwxyz"))
    z.iloc[0, 1] = np.nan
    z.iloc[3, 4] = np.nan
    S = simi.pairwise_similarity(z, "cosine")
    for i in range(8):
        for j in range(8):
            if i != j:
                ok = z.iloc[i].notna() & z.iloc[j].notna()
                u, v = z.iloc[i][ok].to_numpy(), z.iloc[j][ok].to_numpy()
                assert S[i, j] == pytest.approx(u @ v / np.sqrt((u @ u) * (v @ v)), abs=1e-12)
    cen = rng.normal(0, 2, (3, 6))
    lab = np.arange(30) % 3
    tab = pd.DataFrame(cen[lab] + rng.normal(0, 0.3, (30, 6)), index=[f"F{i}" for i in range(30)])
    g = simi.fundamental_similarity_graph(tab, k=4)
    same = lab[:, None] == lab[None, :]
    assert (g.edges & same).sum() / g.edges.sum() > 0.9 and np.array_equal(g.edges, g.edges.T)


def test_standardisation_uses_only_the_cross_section_of_the_date_and_drops_sparse_assets():
    rng = np.random.default_rng(2)
    t = pd.DataFrame(rng.normal(size=(10, 4)), index=list("abcdefghij"), columns=list("wxyz"))
    t.iloc[0, :3] = np.nan
    z = simi.standardise_snapshot(t, winsor=2.0, min_metrics=3)
    assert "a" not in z.index and z.abs().max().max() <= 2.0
    t2 = t.copy()
    t2["extra_constant"] = 1.0
    assert "extra_constant" not in simi.standardise_snapshot(t2).columns


def test_supply_chain_is_blocked_without_data_and_respects_disclosure_and_end_dates():
    with pytest.raises(simi.DataRequired):
        simi.supply_chain_series(None, ["a", "b"], pd.bdate_range("2020-01-01", periods=3))
    with pytest.raises(simi.DataRequired):
        simi.supply_chain_series(pd.DataFrame({"source": ["a"], "target": ["b"]}), ["a", "b"], pd.bdate_range("2020-01-01", periods=3))
    rel = pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"], "disclosed_at": ["2020-03-02", "2020-03-10"], "ended_at": [None, "2020-03-20"], "weight": [2.0, 1.0]})
    dates = pd.to_datetime(["2020-03-01", "2020-03-02", "2020-03-12", "2020-03-20", "2020-04-01"])
    s = simi.supply_chain_series(rel, ["a", "b", "c"], dates)
    W = [g.info["directed_weights"] for g in s.graphs]
    assert W[0].sum() == 0 and W[1][0, 1] == 2.0 and W[1][1, 2] == 0.0
    assert W[2][1, 2] == 1.0 and W[3][1, 2] == 0.0 and W[4][0, 1] == 2.0                       # ended relations drop out on their end date
