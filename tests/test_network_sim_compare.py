"""Simulations with planted truth (recovery metrics with intervals) and the comparison harness (S07.0.23, S07.0.24, S07.0.22): the platform backtest is the one used, scores are point in time, the
planted structure is detected and the null world is not. Everything here is SYNTHETIC."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.network import compare as cp
from src.network import graphs as gr
from src.network import leadlag as ll
from src.network import orthogonal as orth
from src.network import pit, sim


# ------------------------------------------------------------------------------------------------------------------------------------ simulations
def test_simulation_is_reproducible_valid_and_labelled():
    a = sim.simulate_network_panel(n_obs=300, n_assets=10, seed=3)
    b = sim.simulate_network_panel(n_obs=300, n_assets=10, seed=3)
    pd.testing.assert_frame_equal(a["returns"], b["returns"])
    assert "SIMULATED" in a["label"] and np.linalg.eigvalsh(a["true_precision"]).min() > 0
    c = sim.simulate_network_panel(n_obs=300, n_assets=10, seed=3, kappa=0.1)
    assert "kappa=0.1" in c["label"] and not np.allclose(a["returns"].to_numpy(), c["returns"].to_numpy())
    for bad in ({"n_obs": 10}, {"kappa": 1.0}, {"tails": "cauchy"}, {"dynamics": "x"}, {"n_assets": 2}):
        with pytest.raises(ValueError):
            sim.simulate_network_panel(**bad)


def test_planted_residual_covariance_has_the_planted_precision():
    s = sim.simulate_network_panel(n_obs=40000, n_assets=8, n_factors=0, density=0.3, strength=0.5, seed=1)
    emp = np.cov(s["true_residuals"].to_numpy(), rowvar=False)
    np.testing.assert_allclose(np.linalg.inv(emp), s["true_precision"] * 1e4, rtol=0.05, atol=350.0)
    pc = s["true_partial_correlation"]
    assert np.all(pc[s["true_adjacency"]] > 0) and np.all(pc[~s["true_adjacency"] & ~np.eye(8, dtype=bool)] == 0)
    st = sim.simulate_network_panel(n_obs=20000, n_assets=6, n_factors=0, tails="student", nu=5.0, seed=2)["true_residuals"]
    from scipy.stats import kurtosis

    assert kurtosis(st.iloc[:, 0]) > 1.0                                                   # fat tails


def test_recovery_metrics_hand_example_and_auc():
    t = np.zeros((4, 4), bool); t[0, 1] = t[1, 0] = t[2, 3] = t[3, 2] = True
    e = np.zeros((4, 4), bool); e[0, 1] = e[1, 0] = e[0, 2] = e[2, 0] = True
    m = sim.recovery_metrics(t, e)
    assert (m["tp"], m["fp"], m["fn"], m["n_pairs"]) == (1, 1, 1, 6)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    score = np.where(t, 1.0, 0.0) + 0.1
    assert sim.recovery_metrics(t, e, score)["auc"] == 1.0
    assert sim.recovery_metrics(t, e, np.random.default_rng(0).uniform(size=(4, 4)))["auc"] <= 1.0
    lo, hi = sim.wilson(5, 10)
    assert lo < 0.5 < hi


def test_partial_correlation_methods_recover_the_planted_network_with_intervals():
    def run_one(seed):
        s = sim.simulate_network_panel(n_obs=1500, n_assets=12, n_factors=0, density=0.2, strength=0.6, seed=seed)
        g = gr.partial_correlation_graph(s["returns"].to_numpy(), s["names"], method="ols", q=0.05, min_abs=0.0)
        return s["true_adjacency"], g.edges, np.abs(g.signed) + g.weights
    out = sim.recovery_study(run_one, n_rep=15)
    assert out["precision"]["lower"] > 0.8 and out["recall"]["lower"] > 0.8 and out["auc"]["lower"] > 0.95
    assert out["pooled_precision"]["wilson"][0] > 0.8
    # marginal correlation is a worse recoverer of the CONDITIONAL structure than the partial correlation
    def run_marg(seed):
        s = sim.simulate_network_panel(n_obs=1500, n_assets=12, n_factors=0, density=0.2, strength=0.6, seed=seed)
        g = gr.correlation_graph(s["returns"].to_numpy(), s["names"], q=0.05)
        return s["true_adjacency"], g.edges, None
    marg = sim.recovery_study(run_marg, n_rep=15)
    assert marg["precision"]["mean"] < out["precision"]["mean"]


def test_glasso_stability_and_tvgl_recover_the_planted_network():
    def run_one(seed):
        s = sim.simulate_network_panel(n_obs=800, n_assets=10, n_factors=0, density=0.2, strength=0.6, seed=seed)
        g = gr.partial_correlation_graph(s["returns"].to_numpy(), s["names"], method="glasso_stable", alpha=0.1, threshold=0.8, n_subsamples=20, seed=seed)
        return s["true_adjacency"], g.edges, None
    out = sim.recovery_study(run_one, n_rep=6)
    assert out["precision"]["mean"] > 0.75 and out["recall"]["mean"] > 0.6


def test_lead_lag_and_cointegration_recovery_on_simulations():
    def run_ll(seed):
        s = sim.simulate_leadlag(n_obs=800, n_assets=8, seed=seed)
        g = ll.lead_lag_network(s["residuals"].to_numpy(), q=0.05, max_lag=4)
        return s["true_edges"], g.edges, g.weights
    out = sim.recovery_study(run_ll, n_rep=12, directed=True)
    assert out["recall"]["lower"] > 0.8 and out["precision"]["lower"] > 0.8
    from src.network import cointegration as co

    def run_co(seed):
        s = sim.simulate_cointegrated(n_obs=300, n_assets=8, seed=seed)
        g = co.cointegration_graph(co.cumulative_levels(s["residuals"].to_numpy()), q=0.05)
        return s["true_edges"], g.edges, g.weights
    outc = sim.recovery_study(run_co, n_rep=12)
    assert outc["recall"]["mean"] > 0.75 and outc["precision"]["mean"] > 0.8


# ------------------------------------------------------------------------------------------------------------------------------------ weights, engine
def test_scores_to_weights_are_dollar_neutral_unit_gross_and_clipped():
    rng = np.random.default_rng(0)
    sc = pd.DataFrame(rng.normal(size=(30, 10)), index=pd.bdate_range("2020-01-01", periods=30))
    sc.iloc[3, 2] = 1e6                                                                # an outlier is clipped, not allowed to take the whole book
    sc.iloc[5, :8] = np.nan                                                            # too few scores: flat
    w = cp.scores_to_weights(sc)
    assert np.allclose(w.sum(axis=1), 0, atol=1e-12) and np.allclose(w.abs().sum(axis=1)[w.abs().sum(axis=1) > 0], 1.0)
    assert (w.iloc[5] == 0).all() and w.iloc[3].abs().max() <= 0.5 + 1e-12            # dollar neutrality caps one asset at half the gross (the whole long side); with 10 assets a z-score cannot exceed 9/sqrt(10) = 2.85 < 3, so the clip does not bind here and the cap is exactly 0.5 up to rounding (the earlier strict "< 0.5" held or failed on the last bit; the 1e6 outlier inflates the std so every other z-score is ~1e-6 and the clip changes nothing visible)
    assert np.corrcoef(w.iloc[0], sc.iloc[0])[0, 1] > 0.9                              # monotone in the score


def test_run_backtest_is_the_platform_engine_with_the_stated_lag_and_cost():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=60)
    ret = pd.DataFrame(rng.normal(0, 0.01, (60, 6)), index=idx, columns=list("ABCDEF"))
    w = cp.scores_to_weights(pd.DataFrame(rng.normal(size=(60, 6)), index=idx, columns=ret.columns))
    for lag in (0, 1):
        res = cp.run_backtest(w, ret, cost_bps=10.0, signal_lag=lag)
        held = w.shift(lag)
        gross = (held.shift(1) * ret).sum(axis=1)
        trades = held.diff().fillna(held)
        cost = trades.abs().sum(axis=1) * 10.0 / 1e4
        common = res.net_returns.index[5:]
        np.testing.assert_allclose(res.gross_returns.loc[common].to_numpy(), gross.loc[common].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(res.net_returns.loc[common].to_numpy(), (gross - cost).loc[common].to_numpy(), atol=1e-12)


def test_rank_ic_of_a_perfect_and_a_random_score():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2020-01-01", periods=400)
    ret = pd.DataFrame(rng.normal(size=(400, 12)), index=idx)
    perfect = ret.shift(-1)
    assert cp.rank_ic(perfect, ret, 1).mean() > 0.99
    ic = cp.rank_ic(pd.DataFrame(rng.normal(size=ret.shape), index=idx), ret, 1)
    assert abs(ic.mean()) / (ic.std() / np.sqrt(len(ic))) < 3.5


# ------------------------------------------------------------------------------------------------------------------------------------ harness
SUBSET = ["linear_factor", "pca_residual", "pairs", "ml_ridge", "net_partial_neighbour", "net_partial_conditional", "net_spillover", "net_leadlag", "net_orthogonal"]


def _cfg(**kw):
    return cp.HarnessConfig(n_boot=150, ts_window=126, ts_step=21, window=100, step=10, vol_window=40, leadlag_window=150, ml_min_train=150, ml_refit=63, **kw)


def test_all_strategy_scores_are_point_in_time():
    s = sim.simulate_network_panel(n_obs=420, n_assets=10, kappa=0.2, dynamics="spillover", seed=2)
    cfg = _cfg(coint_window=126, coint_step=42)
    names = SUBSET + ["net_cointegration", "net_corr_neighbour", "net_partial_laplacian"]
    def build(d):
        out = cp.build_scores(d["r"], d["f"], cfg, names)["scores"]
        return {k: v for k, v in out.items()}
    res = pit.rewrite_future_check(build, {"r": s["returns"], "f": s["factors"]}, s["returns"].index[330])
    assert res["passed"], res
    assert res["n_compared"] > 3000


def test_harness_output_structure_costs_and_incremental_alpha_fields():
    s = sim.simulate_network_panel(n_obs=700, n_assets=10, kappa=0.2, dynamics="spillover", seed=5)
    out = cp.run_harness(s["returns"], s["factors"], SUBSET, _cfg())
    assert set(out["rows"]) == set(SUBSET)
    for name, r in out["rows"].items():
        assert r["label"] and r["family"] in ("network", "benchmark")
        assert r["cost_drag_ann"] >= 0 and r["annual_turnover"] >= 0
        assert r["capacity"]["capacity"] == "n/a" and "volume" in r["capacity"]["reason"]
        assert r["factor_neutrality"]["mean_net_exposure"] < 1e-9                      # dollar neutral books
        if r["net_sharpe"] == r["net_sharpe"]:
            assert r["gross_sharpe"] >= r["net_sharpe"] - 1e-9                          # costs never help
        assert set(r["cost_sensitivity"]) == {"0.0", "5.0", "10.0", "25.0"}
    net = out["rows"]["net_spillover"]
    assert "alpha_annualised" in net["incremental_alpha_vs_benchmarks"] and set(net["incremental_alpha_vs_benchmarks"]["betas"]) == {"linear_factor", "pca_residual", "pairs", "ml_ridge"}
    ev = out["evidence"]
    assert ev["n_candidates"] == len(SUBSET) and ev["alpha"] == 0.05 and ev["n_aligned_obs"] > 500
    assert "white_reality_check" in ev["fixed_sample"] and "e_bh" in ev["sequential"]
    # orthogonality is exact for the harness' own orthogonalised score
    pc = out["scores"]["pca_residual"]
    u = out["scores"]["net_orthogonal"]
    for d in u.index[-5:]:
        z = np.column_stack([np.ones(10), pc.loc[d]])
        ok = u.loc[d].notna()
        if ok.sum() > 5:
            np.testing.assert_allclose(z[ok.to_numpy()].T @ u.loc[d][ok].to_numpy(), 0.0, atol=1e-8)


def test_harness_detects_planted_spillover_and_not_the_null_world():
    ic, nul = [], []
    for seed in range(3):
        w1 = sim.simulate_network_panel(n_obs=1100, n_assets=12, kappa=0.3, dynamics="spillover", seed=seed, density=0.25)
        w0 = sim.simulate_network_panel(n_obs=1100, n_assets=12, kappa=0.0, seed=seed, density=0.25)
        for world, store in ((w1, ic), (w0, nul)):
            b = cp.build_scores(world["returns"], world["factors"], _cfg(network_residuals="ts"), ["net_spillover"])
            store.append(cp.rank_ic(b["scores"]["net_spillover"], world["returns"], 1).mean())
    assert np.mean(ic) > 0.025 and min(ic) > 0.0
    assert abs(np.mean(nul)) < 0.02


def test_harness_graph_reversion_world_gives_every_reversal_strategy_positive_gross_ic_but_costs_eat_it():
    s = sim.simulate_network_panel(n_obs=1100, n_assets=12, kappa=0.08, dynamics="reversion", seed=4, density=0.25)
    out = cp.run_harness(s["returns"], s["factors"], ["pca_residual", "net_partial_conditional", "net_corr_neighbour"], _cfg(cost_bps=5.0))
    for k, r in out["rows"].items():
        assert r["rank_ic_next_day"]["t"] > 2.0, k
    heavy = cp.run_harness(s["returns"], s["factors"], ["pca_residual"], _cfg(cost_bps=60.0))
    assert heavy["rows"]["pca_residual"]["net_sharpe"] < out["rows"]["pca_residual"]["net_sharpe"] - 1.0
    assert out["rows"]["pca_residual"]["net_sharpe_lag0"] != out["rows"]["pca_residual"]["net_sharpe"]


def test_harness_input_validation():
    s = sim.simulate_network_panel(n_obs=700, n_assets=10, seed=0)
    with pytest.raises(ValueError, match="unknown strategies"):
        cp.run_harness(s["returns"], None, ["magic"], _cfg())
    with pytest.raises(ValueError, match="at least 8 assets"):
        cp.run_harness(s["returns"].iloc[:, :5], None, ["pca_residual"], _cfg())
    with pytest.raises(ValueError):
        cp.HarnessConfig(signal_lag=5).validate()
    with pytest.raises(ValueError):
        cp.run_harness(s["returns"].iloc[:100], None, ["pca_residual"], _cfg())


def test_pca_residual_graphs_need_regularised_partial_correlation():
    """A finding pinned as a test: the correlation matrix of PCA residuals is rank deficient, so the OLS partial correlation refuses it instead of returning meaningless numbers."""
    s = sim.simulate_network_panel(n_obs=400, n_assets=10, seed=1)
    from src.network import factors as fm

    res = fm.rolling_pca_residuals(s["returns"], 3, 200, 400).residuals.dropna()
    with pytest.raises(gr.GraphError, match="singular"):
        gr.partial_correlation_graph(res.to_numpy(), method="ols")
    assert gr.partial_correlation_graph(res.to_numpy(), method="glasso", alpha=0.15).n_edges >= 0
