"""The Network endpoints: validated requests, labelled sources, results that come from the computation (planted truth recovered, null world not), size caps, JSON without NaN, the blocked supply-chain answer."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe

warnings.filterwarnings("ignore")
P = "/api/network/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("net_api")
    bundle = make_bundle(n_assets=10, n=1500, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


SIM = {"source": "simulated", "n_obs": 700, "n_assets": 12, "seed": 1}


def test_catalog_lists_methods_limits_references_and_what_is_blocked(app):
    c = _safe(app.extra_get[P + "catalog"]({}))
    assert c["sources"] == ["simulated", "platform", "user"] and len(c["platform_tickers"]) == 10
    assert {"net_partial_conditional", "pca_residual", "ml_ridge", "net_cointegration"} <= {s["name"] for s in c["strategies"]}
    assert "customer-supplier" in c["blocked"]["supply_chain"] and "NOT verified" in c["references"]["engle_granger_johansen_granger"]["status"]
    assert c["limits"]["rows"] == 4000 and any("association" in n for n in c["notes"])


def test_residuals_endpoint_ts_pca_cs_with_audit(app):
    out = post(app, "residuals", {**SIM, "residual_model": "ts", "ts_window": 120, "audit": True})
    assert out["source"] == "simulated" and out["data_kind"] == "synthetic" and "SIMULATED" in out["source_description"]
    assert out["details"]["factors"] == ["market"] and len(out["variance_removed"]) == 12 and out["mean_abs_correlation_residuals"] < out["mean_abs_correlation_returns"]
    assert out["pit_audit"]["passed"] is True and out["latest_betas"]["columns"] == ["market"]
    pca = post(app, "residuals", {**SIM, "residual_model": "pca", "pca_k": 2, "ts_window": 120})
    assert pca["details"]["k"] == 2 and any("rank-deficient" in w for w in pca["warnings"])
    cs = post(app, "residuals", {**SIM, "residual_model": "cs", "ts_window": 120})
    assert cs["model"] == "cs"
    true = post(app, "residuals", {**SIM, "factor_set": "true", "ts_window": 120})
    assert "oracle" in true["source_description"] and true["details"]["factors"] == ["F1", "F2"]


def test_graph_endpoint_recovers_the_planted_network_and_reports_centrality(app):
    out = post(app, "graph", {**SIM, "n_obs": 1500, "n_assets": 10, "factor_set": "true", "type": "partial_ols", "window": 400, "q": 0.05, "min_abs": 0.0, "residual_model": "ts", "ts_window": 200})
    assert out["type"] == "partial_ols" and out["recovery"]["precision"] > 0.7 and out["recovery"]["recall"] > 0.5 and out["recovery"]["auc"] > 0.85
    assert len(out["adjacency"]) == 10 and {"degree", "strength", "eigenvector", "pagerank"} <= set(out["centrality"][0])
    assert all(e["p_value"] is not None for e in out["edges"]) and out["window_end"] > out["window_start"]
    for t in ("correlation", "glasso", "partial_lw"):
        assert post(app, "graph", {**SIM, "type": t, "window": 150, "ts_window": 120})["type"] == t
    stable = post(app, "graph", {**SIM, "type": "glasso_stable", "window": 200, "n_subsamples": 10, "ts_window": 120})
    assert stable["parameters"].get("threshold") is not None
    with pytest.raises(ApiError, match="singular"):
        post(app, "graph", {**SIM, "type": "partial_ols", "window": 150, "residual_model": "pca", "ts_window": 120, "ts_step": 250, "as_of": 300})


def test_dynamic_endpoint_topology_and_bootstrap(app):
    out = post(app, "dynamic", {**SIM, "type": "partial_ols", "window": 150, "step": 20, "ts_window": 120, "bootstrap": True, "n_boot": 10})
    assert out["n_graphs"] >= 15 and len(out["density"]) == out["n_graphs"] and len(out["jaccard"]["values"]) == out["n_graphs"] - 1
    assert 0 <= out["mean_jaccard"] <= 1 and out["bootstrap"]["n_boot_used"] > 0 and out["spectral"]["overlap"]
    assert "persistence" in out and out["break_rule"]
    f = post(app, "dynamic", {**SIM, "n_obs": 800, "n_assets": 8, "type": "tvgl_filtered", "block": 60, "lam": 0.08, "beta": 0.3, "ts_window": 120})
    assert any("FILTERED" in n for n in f["notes"])
    with pytest.raises(ApiError, match="graphs requested"):
        post(app, "dynamic", {**SIM, "n_obs": 3000, "window": 100, "step": 5, "ts_window": 120})


def test_leadlag_endpoint_recovers_planted_links_with_direction(app):
    out = post(app, "leadlag", {**SIM, "scenario": "leadlag", "n_obs": 900, "n_assets": 8, "max_lag": 4})
    assert out["recovery"]["recall"] >= 0.66 and out["recovery"]["precision"] >= 0.66
    assert any(e["source"] == "S1" and e["target"] == "S2" and e["lag"] == 2 for e in out["edges"])
    g = post(app, "leadlag", {**SIM, "scenario": "leadlag", "n_obs": 900, "n_assets": 8, "method": "granger", "p": 2})
    assert g["method"].startswith("granger") and g["n_edges"] >= 2


def test_cointegration_endpoint_pairs_hedges_and_johansen(app):
    out = post(app, "cointegration", {**SIM, "scenario": "cointegration", "n_obs": 400, "n_assets": 8, "window": 300, "johansen": True})
    assert out["recovery"]["recall"] >= 0.66 and out["n_pairs_tested"] == 28 and out["engle_granger_critical_values"]["5%"] < -3.2
    first = out["edges"][0]
    assert first["p_value"] < 0.05 and first["half_life"] > 0 and first["johansen_rank_95"] in (1, 2)
    with pytest.raises(ApiError, match="between"):
        post(app, "cointegration", {**SIM, "n_assets": 25, "scenario": "cointegration"})


def test_signals_endpoint_scores_one_date(app):
    out = post(app, "signals", {**SIM, "scenario": "spillover", "n_obs": 700, "ts_window": 120, "window": 100, "history": 60})
    assert out["modes"][0] == "neighbour" and len(out["table"]) == 12 and out["asset"] == "S1"
    row = out["table"][0]
    assert {"state", "score_neighbour", "ou_s_score", "contagion", "pagerank"} <= set(row) and len(out["history"]["dates"]) == 60
    assert "conditional" in out["modes"]


def test_compare_endpoint_runs_the_harness_and_labels_simulation(app):
    out = post(app, "compare", {**SIM, "n_obs": 800, "n_assets": 10, "scenario": "spillover", "strategies": ["linear_factor", "pca_residual", "ml_ridge", "net_partial_neighbour", "net_spillover"], "n_boot": 100, "cost_bps": 5})
    assert {r["strategy"] for r in out["rows"]} == {"linear_factor", "pca_residual", "ml_ridge", "net_partial_neighbour", "net_spillover"}
    assert any("SIMULATED" in w for w in out["warnings"]) and out["evidence"]["n_candidates"] == 5 and out["verdict"]
    row = next(r for r in out["rows"] if r["strategy"] == "net_spillover")
    assert row["family"] == "network" and row["alpha_vs_benchmarks"] is not None and row["capacity"] == "n/a" and row["gross_sharpe"] >= row["net_sharpe"] - 1e-9
    assert out["curves"]["series"]["net_spillover"] and "BacktestEngine" in out["execution"]
    with pytest.raises(ApiError, match="too long"):
        post(app, "compare", {**SIM, "n_obs": 4000, "n_assets": 20})
    with pytest.raises(ApiError, match="strategies must be"):
        post(app, "compare", {**SIM, "strategies": ["alpha_machine"]})


def test_compare_on_platform_data_is_labelled_historical_and_reports_capacity(app):
    out = post(app, "compare", {"source": "platform", "strategies": ["pca_residual", "net_partial_conditional"], "rows": 1400, "n_boot": 100})
    assert out["data_kind"] == "historical" and any("HISTORICAL" in w for w in out["warnings"])
    assert all(isinstance(r["capacity"], (int, float, str)) for r in out["rows"]) and out["rows"][0]["capacity_note"]


def test_recovery_endpoint_intervals_and_null_methods(app):
    out = post(app, "recovery", {"kind": "partial", "method": "ols", "n_obs": 800, "n_assets": 10, "n_rep": 6})
    assert out["data_kind"] == "synthetic" and out["precision"]["lower"] > 0.5 and out["pooled_precision"]["wilson"][0] > 0.5 and out["n_rep"] == 6
    for kind in ("leadlag", "cointegration"):
        assert post(app, "recovery", {"kind": kind, "n_obs": 400, "n_assets": 8, "n_rep": 4})["recall"]["mean"] > 0.4
    with pytest.raises(ApiError):
        post(app, "recovery", {"kind": "partial", "method": "magic"})


def test_similarity_endpoint_labels_fundamentals_and_the_blocked_supply_chain(app):
    lab = post(app, "similarity", {"kind": "labels", "source": "platform"})
    assert lab["n_edges"] >= 0 and lab["levels"] == ["group", "asset_class"] and any("today's classifications" in w for w in lab["warnings"])
    user = post(app, "similarity", {"kind": "labels", "source": "user", "levels": {"industry": {"A": "x", "B": "x", "C": "y"}, "sector": {"A": "s", "B": "s", "C": "s"}}})
    assert user["n_edges"] == 3
    fund = post(app, "similarity", {"kind": "fundamental", "source": "simulated", "n_assets": 30, "clusters": 3, "k": 4})
    assert fund["planted_cluster_precision"] > 0.9 and any("bundles no fundamentals" in n for n in fund["notes"])
    blocked = post(app, "similarity", {"kind": "supply_chain"})
    assert blocked["blocked"] is True and "customer-supplier" in blocked["requirement"]
    ok = post(app, "similarity", {"kind": "supply_chain", "relations": [{"source": "A", "target": "B", "disclosed_at": "2020-02-01", "weight": 0.4}]})
    assert ok["blocked"] is False and ok["n_edges"] == 1
    with pytest.raises(ApiError):
        post(app, "similarity", {"kind": "fundamental", "source": "user", "table": {"A": {"m": "x"}}})


def test_gnn_endpoint_shows_graph_models_use_the_true_graph(app):
    out = post(app, "gnn", {"n_dates": 500, "n_assets": 12, "epochs": 80, "seed": 0})
    r2 = {r["model"]: r["test_r2"] for r in out["rows"]}
    assert r2["gcn"] > r2["mlp"] and r2["gcn"] > r2["gcn_wrong_graph"] and out["data_kind"] == "synthetic"
    with pytest.raises(ApiError):
        post(app, "gnn", {"models": ["transformer"]})


def test_asynchronous_endpoint_hy_beats_previous_tick(app):
    out = post(app, "asynchronous", {"theta": 0.04, "rho": 0.6, "n_ticks": 1500, "n_fine": 15000, "n_rep": 12, "seed": 2})
    assert abs(out["hayashi_yoshida"]["mean"] - 0.6) < abs(out["previous_tick"]["mean"] - 0.6) and out["lead_lag"]["share_within_0.011"] > 0.6


def test_audit_endpoint_passes_for_every_construction(app):
    for what in ("residuals", "correlation_graph", "partial_graph", "relative_value", "ou_scores", "strategy_scores"):
        out = post(app, "audit", {**SIM, "n_obs": 600, "n_assets": 10, "construction": what, "ts_window": 120, "window": 80})
        assert out["audit"]["passed"] is True, (what, out["audit"])


def test_validation_errors_unknown_keys_types_and_user_source(app):
    with pytest.raises(ApiError, match="no setting"):
        post(app, "graph", {**SIM, "banana": 1})
    with pytest.raises(ApiError, match="between"):
        post(app, "graph", {**SIM, "window": 5})
    with pytest.raises(ApiError, match="must be a number"):
        post(app, "graph", {**SIM, "window": True})
    with pytest.raises(ApiError, match="one of"):
        post(app, "graph", {**SIM, "type": "voodoo"})
    with pytest.raises(ApiError, match="source must be"):
        post(app, "graph", {"source": "dream"})
    with pytest.raises(ApiError, match="no bundled price file"):
        post(app, "graph", {"source": "platform", "tickers": ["NOPE1", "NOPE2", "NOPE3", "NOPE4", "NOPE5", "NOPE6"]})
    with pytest.raises(ApiError, match="list of rows"):
        post(app, "graph", {"source": "user", "returns": "abc"})
    with pytest.raises(ApiError, match="outside"):
        post(app, "graph", {**SIM, "ts_window": 120, "as_of": 5})
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, (400, 8)).tolist()
    out = post(app, "graph", {"source": "user", "returns": x, "type": "correlation", "window": 100, "residual_model": "none"})
    assert out["source"] == "user_file" and out["data_kind"] == "user-supplied" and "placeholders" in out["source_description"]
    x[3][2] = float("nan")
    with pytest.raises(ApiError, match="missing"):
        post(app, "graph", {"source": "user", "returns": x})
