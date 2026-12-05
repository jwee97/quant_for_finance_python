"""ROUND 2 (part b): OU Dickey-Fuller gate, Engle-Granger trend 'n', snapshot NaN, supply-chain weights, GNN re-initialisation, capacity with the linear cost. Independent references only."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from statsmodels.tsa.stattools import adfuller, coint

from src.network import cointegration as co
from src.network import gnn
from src.network import graphs as gr
from src.network import signals as sg
from src.network import similarity as simi

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def _wilson(k, n, z=2.576):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------------------------------------------------------------------- OU gate
def test_ou_df_t_equals_the_statsmodels_adf_statistic_and_the_gate_keeps_its_default_behaviour():
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(60, 4)), axis=0)
    f = sg.ou_fit_window(X)
    for j in range(4):
        ref = adfuller(X[:, j], maxlag=0, regression="c", autolag=None)[0]
        assert f["df_t"][j] == pytest.approx(ref, abs=1e-9)
    idx = pd.bdate_range("2020-01-01", periods=200)
    r = pd.DataFrame(rng.normal(0, 0.01, (200, 3)), index=idx, columns=list("abc"))
    default = sg.ou_scores(r, 60)
    gated = sg.ou_scores(r, 60, df_critical=-2.86)
    assert gated["s_score"].notna().sum().sum() <= default["s_score"].notna().sum().sum()
    assert np.array_equal(default["s_score"].to_numpy(), sg.ou_scores(r, 60, df_critical=None)["s_score"].to_numpy(), equal_nan=True)


def test_ou_df_gate_pass_rate_on_random_walks_falls_to_the_size_of_the_test_and_true_ou_still_passes():
    rng = np.random.default_rng(1)
    reps = 1500
    rw = ou = rw_default = 0
    for _ in range(reps):
        X = np.cumsum(rng.normal(size=60))[:, None]
        f = sg.ou_fit_window(X)
        half = f["half_life_periods"][0]
        in_range = bool(np.isfinite(half) and 1.0 <= half <= 30.0)
        rw_default += in_range
        rw += in_range and f["df_t"][0] < -2.86
        lev = np.zeros(60)
        for t in range(1, 60):
            lev[t] = 0.8 * lev[t - 1] + rng.normal()
        g = sg.ou_fit_window(lev[:, None])
        h = g["half_life_periods"][0]
        ou += bool(np.isfinite(h) and 1.0 <= h <= 30.0 and g["df_t"][0] < -2.86)
    lo, hi = _wilson(rw, reps)
    print("random-walk windows passing: default gate", rw_default / reps, " DF gate", rw / reps, " true OU(0.8) passing DF gate", ou / reps)
    assert rw_default / reps > 0.7                                                               # the default gate does not screen random walks
    assert hi < 0.09                                                                              # the DF gate does (size of the 5% test, conditioned on the half-life range)
    assert ou / reps > 0.35                                                                       # and keeps real reversion (power of a 60-point DF test at phi = 0.8 is about 0.46 here)


# ---------------------------------------------------------------------------------------------------------------------------- Engle-Granger trend n
def test_engle_granger_trend_n_returns_the_statsmodels_statistic_and_p_value_with_nan_critical_values_and_a_note():
    rng = np.random.default_rng(2)
    for _ in range(3):
        y, x = np.cumsum(rng.normal(size=250)), np.cumsum(rng.normal(size=250))
        r = co.engle_granger(y, x, trend="n")
        s = coint(y, x, trend="n", maxlag=0, autolag=None)
        assert r["statistic"] == pytest.approx(s[0], abs=1e-9) and r["p_value"] == pytest.approx(s[1], abs=1e-9)
        assert all(np.isnan(v) for v in r["critical_values"].values()) and "no critical values" in r["critical_values_note"]
    c = co.engle_granger(np.cumsum(rng.normal(size=250)), np.cumsum(rng.normal(size=250)))
    assert c["critical_values_note"] is None and all(np.isfinite(v) for v in c["critical_values"].values())


# ---------------------------------------------------------------------------------------------------------------------------- snapshot NaN / supply chain
def _long(rows):
    return pd.DataFrame(rows, columns=["security_id", "metric_code", "value", "period_end", "available_at"]).assign(
        period_end=lambda d: pd.to_datetime(d["period_end"]), available_at=lambda d: pd.to_datetime(d["available_at"]))


def test_snapshot_keeps_a_missing_newest_figure_missing_and_stays_point_in_time():
    long = _long([("A", "pe", 10.0, "2020-12-31", "2021-02-15"), ("A", "pe", np.nan, "2021-03-31", "2021-05-10"), ("B", "pe", 3.0, "2021-03-31", "2021-05-10"),
                  ("A", "roe", 0.1, "2020-12-31", "2021-02-15")])
    after = simi.snapshot_from_long(long, "2021-06-01")
    assert np.isnan(after.loc["A", "pe"]) and after.loc["A", "roe"] == 0.1 and after.loc["B", "pe"] == 3.0
    before = simi.snapshot_from_long(long, "2021-04-01")                                         # the NaN row is not yet public: the older figure IS the latest known
    assert before.loc["A", "pe"] == 10.0 and "B" not in before.index
    long2 = pd.concat([long, _long([("A", "pe", 999.0, "2021-06-30", "2021-08-01")])])
    pd.testing.assert_frame_equal(simi.snapshot_from_long(long2, "2021-06-01"), after)           # a later row changes nothing
    assert simi.snapshot_from_long(long, "2021-06-01", min_available=2).index.tolist() == []     # min_available filters on OBSERVED metrics (A has one, B has one)
    assert sorted(simi.snapshot_from_long(long, "2021-06-01", min_available=1).index) == ["A", "B"]


def test_supply_chain_missing_weights_count_one_malformed_ones_are_refused():
    rel = pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"], "disclosed_at": ["2021-01-05", "2021-02-05"], "weight": [2.0, np.nan]})
    s = simi.supply_chain_series(rel, ["a", "b", "c"], pd.to_datetime(["2021-03-01"]))
    W = s.graphs[0].info["directed_weights"]
    assert W[0, 1] == 2.0 and W[1, 2] == 1.0
    for bad in (pd.DataFrame({"source": ["a"], "target": ["b"], "disclosed_at": ["2021-01-05"], "weight": ["heavy"]}), pd.DataFrame({"source": ["a"], "target": ["b"], "disclosed_at": ["2021-01-05"], "weight": [-1.0]}),
                pd.DataFrame({"source": ["a"], "target": ["b"], "disclosed_at": ["not a date"]}), pd.DataFrame({"source": ["a"], "target": ["b"], "disclosed_at": [None]}),
                pd.DataFrame({"source": ["a"], "target": ["b"], "disclosed_at": ["2021-01-05"], "weight": [np.inf]})):
        with pytest.raises(gr.GraphError):
            simi.supply_chain_series(bad, ["a", "b"], pd.to_datetime(["2021-03-01"]))


# ---------------------------------------------------------------------------------------------------------------------------- GNN re-initialisation
@pytest.mark.parametrize("kind", ["gcn", "gat", "mlp"])
def test_training_depends_on_the_seed_and_the_architecture_only_not_on_the_global_torch_state(kind):
    task = gnn.simulate_gnn_task(260, 9, 0.3, 0.5, seed=4)
    X, y, A = task["X"][:180], task["y"][:180], task["A"]
    runs = []
    for g in (11, 22, 33):
        torch.manual_seed(g)                                                                      # some unrelated earlier use of torch
        torch.randn(7 + g)
        m = gnn.NodeGNN(kind, 2, 8, 2)
        runs.append(gnn.fit_node_regressor(m, X, A, y, 12, 0.01, 1e-4, 5))
    assert runs[0] == runs[1] == runs[2]
    other = gnn.fit_node_regressor(gnn.NodeGNN(kind, 2, 8, 2), X, A, y, 12, 0.01, 1e-4, 6)
    assert other != runs[0]                                                                       # a different seed gives a different run
    # the temporal model: GRU and linear layers re-initialise too
    torch.manual_seed(1)
    t1 = gnn.TemporalGNN(2, 6)
    torch.manual_seed(2)
    t2 = gnn.TemporalGNN(2, 6)
    torch.manual_seed(5)
    gnn.reinitialise(t1)
    torch.manual_seed(5)
    gnn.reinitialise(t2)
    for (n1, p1), (n2, p2) in zip(t1.named_parameters(), t2.named_parameters()):
        assert torch.equal(p1, p2), n1


def test_reinitialisation_does_not_change_what_the_layers_compute():
    """The formula checks of round 1 still hold after the fix: the GCN layer equals D^-1/2 (A+I) D^-1/2 H W + b with the re-initialised weights."""
    rng = np.random.default_rng(0)
    A = np.triu(rng.uniform(size=(6, 6)) < 0.5, 1).astype(float)
    A = A + A.T
    layer = gnn.GCNLayer(3, 4, activation=False)
    torch.manual_seed(3)
    gnn.reinitialise(torch.nn.ModuleList([layer]))
    H = rng.normal(size=(6, 3)).astype(np.float32)
    out = layer(torch.tensor(H), torch.tensor(A).float()).detach().numpy()
    At = A + np.eye(6)
    D = np.diag(At.sum(1) ** -0.5)
    np.testing.assert_allclose(out, D @ At @ D @ H @ layer.lin.weight.detach().numpy().T + layer.bias.detach().numpy(), atol=1e-5)
    assert float(layer.bias.abs().max()) == 0.0
