"""Applications of the fitted intensity: forecasts against Monte Carlo and against the past-only rule, out-of-sample scores, liquidity-shock probabilities, networks, market making and execution timing in the
synthetic flow world (with cross-checks against the existing simulators), and the adapters to the order-flow, impact and limit-order-book tools."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.engine.costs import ImpactModel
from src.microstructure import execution
from src.microstructure import hawkes as hk
from src.microstructure import hawkes_apps as ha
from src.microstructure import hawkes_sim as hs
from src.microstructure import market_making as mm
from src.microstructure import order_flow as of
from src.microstructure.lob import simulate_lob

P2 = hk.HawkesParams.simple([0.5, 0.3], [[0.4, 0.15], [0.1, 0.3]], [[8.0, 6.0], [6.0, 10.0]])


@pytest.fixture(scope="module")
def flow():
    return hs.simulate_cluster(P2, 600.0, seed=1)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- forecasting
def test_expected_counts_equal_monte_carlo_from_the_observed_state(flow):
    t0 = 300.0
    fc = ha.forecast_intensity(flow, P2, t0, 3.0)
    R0 = ha.decayed_states(flow.truncate(t0), P2, [t0])[0]
    cnt = np.array([hs.simulate_hawkes(P2, t0 + 3.0, seed=s, R0=R0, t0=t0).counts for s in range(1200)])
    se = cnt.std(axis=0, ddof=1) / np.sqrt(len(cnt))
    assert np.all(np.abs(cnt.mean(axis=0) - fc["expected_counts"]) < 4 * se)


def test_the_forecast_relaxes_to_the_stationary_mean_and_starts_at_the_current_intensity(flow):
    fc = ha.forecast_intensity(flow, P2, 300.0, 40.0, n_grid=200)
    assert np.allclose(fc["mean_intensity"][-1], hs.theory_mean_intensity(P2), rtol=1e-3)
    assert np.allclose(fc["mean_intensity"][0], fc["current_intensity"], rtol=1e-9)
    assert np.allclose(fc["current_intensity"], hk.intensity_at(flow.truncate(300.0), P2, [300.0 + 1e-12])[0], rtol=1e-6)


def test_the_forecast_uses_the_past_only_whatever_happens_later(flow):
    a = ha.forecast_intensity(flow, P2, 300.0, 2.0)
    rewritten = hk.EventData([np.r_[t[t <= 300.0], np.sort(np.random.default_rng(3).uniform(300.0, 600.0, 400))] for t in flow.times], 600.0)
    b = ha.forecast_intensity(rewritten, P2, 300.0, 2.0)
    assert np.allclose(a["mean_intensity"], b["mean_intensity"]) and a["expected_counts"] == b["expected_counts"]


def test_out_of_sample_log_predictive_likelihood_prefers_the_hawkes_model_and_the_blocks_add_up(flow):
    models = ha.fit_benchmarks(flow, 400.0)
    sc = ha.predictive_scores(flow, models, 400.0)
    assert sc["models"]["hawkes"]["gain_per_event"] > 0.1 and sc["models"]["poisson"]["gain_per_event"] == 0.0
    assert sum(sc["block_scores"]["hawkes"]) == pytest.approx(sc["models"]["hawkes"]["loglik"])
    whole = hk.loglik(flow, models["hawkes"][0], None, 400.0)
    assert whole == pytest.approx(sc["models"]["hawkes"]["loglik"], rel=1e-6)          # blocks chain exactly to the whole test segment


def test_predictive_scores_favour_the_factor_when_the_clustering_is_a_common_factor():
    ev, cov, _ = hs.simulate_cox_loggaussian(900.0, [1.0, 0.8], [1.0, 0.8], sd=0.8, theta=0.7, seed=4)
    m = ha.fit_benchmarks(ev, 600.0, cov=cov)
    sc = ha.predictive_scores(ev, m, 600.0)["models"]
    assert sc["cox"]["gain_per_event"] > sc["hawkes"]["gain_per_event"] and sc["cox"]["gain_per_event"] > 0.1


def test_count_forecast_evaluation_reports_both_errors_and_uses_only_the_past(flow):
    fe = ha.forecast_evaluation(flow, P2, 400.0, 2.0)
    assert len(fe["origins"]) == 100 and all(np.isfinite(v["rmse_hawkes"]) for v in fe["metrics"].values())
    # the Hawkes forecast of window k depends on events up to its origin only: rewriting the window itself changes nothing in the forecast
    changed = hk.EventData([np.r_[t[t <= 410.0], np.sort(np.random.default_rng(2).uniform(410.0, 600.0, 300))] for t in flow.times], 600.0)
    fe2 = ha.forecast_evaluation(changed, P2, 400.0, 2.0)
    assert fe2["components"]["type0"]["forecast"][:3] == fe["components"]["type0"]["forecast"][:3]


def test_burst_probability_matches_the_poisson_tail_without_excitation_and_direct_monte_carlo_with_it(flow):
    from scipy import stats

    pois = hk.HawkesParams.simple([0.8, 0.5], np.zeros((2, 2)), 5.0)
    pb = ha.burst_probability(flow, pois, 300.0, 2.0, 3, n_sims=1500, seed=1)
    exact = float(stats.poisson.sf(2, 1.3 * 2.0))
    assert pb["wilson95"][0] <= exact <= pb["wilson95"][1]
    pb2 = ha.burst_probability(flow, P2, 300.0, 2.0, 3, n_sims=800, seed=1)
    R0 = ha.decayed_states(flow.truncate(300.0), P2, [300.0])[0]
    direct = np.mean([sum(hs.simulate_hawkes(P2, 302.0, seed=10_000 + s, R0=R0, t0=300.0).counts) >= 3 for s in range(800)])
    assert abs(pb2["probability"] - direct) < 4 * np.sqrt(0.25 / 800 * 2)
    assert ha.burst_probability(flow, P2, 300.0, 2.0, 60, n_sims=100, seed=1)["probability"] == 0.0


def test_liquidity_shock_evaluation_returns_scored_calibrated_forecasts(flow):
    le = ha.liquidity_shock_evaluation(flow, P2, 400.0, 2.0, n_sims=60, max_origins=20)
    assert 0 <= le["brier"]["hawkes"] <= 1 and le["n_origins"] == 20 and sum(r["n"] for r in le["reliability"]) == 20
    assert le["count_threshold"] >= 1 and set(le["brier"]) == {"hawkes", "climatology", "poisson"}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- cancellation, networks
def test_book_simulator_keeps_queues_positive_and_the_cancel_rate_proportional_to_the_queue():
    ev, cov, info = hs.simulate_book_events(300.0, seed=1, alpha=np.zeros((6, 6)))        # no excitation: cancellation is Poisson with rate theta q(t)
    q = np.exp(cov.factors)
    assert q.min() >= 1 - 1e-9 and ev.names == hs.BOOK_TYPES
    exposure = (np.diff(cov.edges)[:, None] * q).sum(axis=0)
    est = ev.counts[4:6] / exposure
    assert np.all(np.abs(est - 0.06) < 4 * np.sqrt(0.06 / exposure))


def test_cancellation_study_finds_queue_dependence_and_a_kappa_in_the_right_range():
    r = ha.cancellation_study(T=200.0, seed=2, theta_cancel=0.1, std_errors=False)
    assert r["label"] == "simulated" and r["lr_queue_dependence"]["p_value"] < 1e-3
    assert 0.5 < r["estimated"]["kappa_bid"] < 2.5 and 0.5 < r["estimated"]["kappa_ask"] < 2.5 and r["branching_ratio"] < 0.99


def test_cross_asset_network_detects_the_true_edges_and_the_factor_removes_false_ones():
    r = ha.cross_asset_study(n_assets=3, T=400.0, seed=1, common_factor_sd=0.7, edges=((0, 1, 0.3),))
    plain, adj = r["specifications"]["plain"]["edge_recovery"], r["specifications"]["factor_adjusted"]["edge_recovery"]
    assert adj["recall"] == 1.0 and adj["precision"] >= plain["precision"] and adj["false_positive"] <= plain["false_positive"]
    assert r["label"] == "simulated"


def test_network_summary_arithmetic():
    p = hk.HawkesParams.simple([0.4, 0.4, 0.4], [[0.2, 0.0, 0.0], [0.3, 0.2, 0.0], [0.0, 0.25, 0.2]], 5.0)
    n = ha.excitation_network(p, ["a", "b", "c"], threshold=0.1, truth=np.array(p.alpha[0]))
    assert n["n_edges_detected"] == 2 and n["density"] == pytest.approx(2 / 6) and n["reciprocity"] == 0.0
    assert n["edge_recovery"]["precision"] == 1.0 and n["edge_recovery"]["recall"] == 1.0
    out = {x["name"]: x["out_strength"] for x in n["nodes"]}
    assert out["a"] == pytest.approx(0.3) and out["b"] == pytest.approx(0.25) and out["c"] == 0.0
    assert sum(x["perron_share"] for x in n["nodes"]) == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- strategies
def test_market_making_reduces_to_the_existing_simulator_in_the_poisson_limit():
    """With no clustering and no price impact of flow the event-driven maker's fill count matches the time-stepped simulator with A = the market-order rate."""
    w = ha.FlowWorld(mu=1.0, self_exc=0.0, cross_exc=0.0, iota=0.0, sigma=0.3)
    gamma, k, T = 0.1, 1.5, 20.0
    r = ha.market_making_study(n_paths=120, T=T, dt=0.05, gamma=gamma, k=k, seed=3, world=w)
    ref = mm.simulate_market_making("as", n_paths=2000, horizon=T, steps=400, s0=100.0, sigma=0.3, gamma=gamma, k=k, A=1.0, seed=3)
    pol = r["policies"]["as_naive"]
    assert abs(pol["mean_fills"] - ref["mean_trades"]) < 4 * np.sqrt(ref["mean_trades"] / 120) + 0.05 * ref["mean_trades"]


def test_intensity_aware_quoting_changes_inventory_risk_and_reports_paired_standard_errors():
    r = ha.market_making_study(n_paths=60, T=30.0, seed=5)
    d = r["paired_differences"]["as_intensity_aware_minus_as_unconditional:mean_abs_inventory"]
    assert set(r["policies"]) == {"as_naive", "as_unconditional", "as_intensity_aware"} and np.isfinite(d["se"]) and r["label"] == "simulated"
    assert r["fitted_flow"]["branching_ratio"] == pytest.approx(r["fitted_flow"]["true_branching_ratio"], abs=0.2)
    assert all("profit" not in n.lower() or "no profit claim" in n.lower() for n in r["notes"])


def test_execution_twap_arm_matches_the_existing_implementation_shortfall_simulator():
    w = ha.FlowWorld(mu=0.5, self_exc=0.0, cross_exc=0.0, iota=0.0, sigma=0.4)
    r = ha.execution_timing_study(n_paths=800, T=20.0, n_slices=20, shares=100.0, eta=0.02, gamma_perm=0.0005, seed=4, world=w, depletion=0.0)
    tw = r["scenarios"]["placebo"]["twap"]
    ref = execution.implementation_shortfall(np.full(20, 5.0), 0.4, 0.02, 0.0005, 1.0, s0=100.0, n_paths=20000, seed=1)
    se = np.hypot(tw["sd"] / np.sqrt(800), ref["std"] / np.sqrt(20000) / 100.0)
    assert abs(tw["mean_shortfall"] - ref["mean"] / 100.0) < 4 * se


def test_execution_timing_scenarios_placebo_and_signs():
    r = ha.execution_timing_study(n_paths=200, seed=1)
    s = r["scenarios"]
    assert set(s) == {"placebo", "depletion_only", "information_only", "both"} and r["label"] == "simulated"
    # in the placebo no rule can beat TWAP: unequal slices only add convex impact cost
    assert s["placebo"]["avoid_intensity"]["minus_twap"]["mean"] > -3 * s["placebo"]["avoid_intensity"]["minus_twap"]["se"]
    # accelerating into forecast sell pressure is not the same decision as avoiding intensity: the two differ
    assert s["both"]["accelerate_adverse"]["minus_twap"]["mean"] != s["both"]["avoid_intensity"]["minus_twap"]["mean"]


def test_decisions_depend_on_events_before_the_slice_only():
    """Rewriting the flow after a slice start cannot change the forecast the rule used at that start."""
    w = ha.FlowWorld()
    ev = w.flow(20.0, 3)
    p = w.params
    grid = np.arange(20) * 1.0
    a = ha.decayed_states(ev, p, grid - 1e-12)
    ev2 = hk.EventData([np.r_[t[t < 10.0], np.sort(np.random.default_rng(1).uniform(10.0, 20.0, 40))] for t in ev.times], 20.0)
    b = ha.decayed_states(ev2, p, grid - 1e-12)
    assert np.allclose(a[:10], b[:10])


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- adapters
def test_trades_to_events_classifies_with_the_existing_rules_and_labels_the_source():
    t = np.arange(1.0, 9.0)
    px = np.array([10.0, 10.1, 10.1, 10.0, 10.2, 10.2, 10.1, 10.3])
    ev = ha.trades_to_events(t, px, size=np.arange(1, 9), T=10.0)
    sg = of.tick_rule(pd.Series(px)).dropna()
    assert ev.source == "user_file" and ev.n == len(sg) == 7 and ev.names == ["market_sell", "market_buy"]
    assert len(ev.times[1]) == int((sg > 0).sum()) and ev.marks[0].min() > 0
    lr = ha.trades_to_events(t, px, bid=px - 0.05, ask=px + 0.05, T=10.0)
    assert lr.n >= 7
    with pytest.raises(ValueError):
        ha.trades_to_events(t[::-1], px)
    with pytest.raises(ValueError):
        ha.trades_to_events(t, px, size=-np.ones(8))


def test_lob_adapter_maps_every_event_and_limit_and_market_orders_of_the_zero_intelligence_book_do_not_self_excite():
    lob = simulate_lob(n_events=2000, seed=1)
    ev = ha.lob_frame_to_events(lob)
    assert ev.n == int(lob["event"].isin(ev.names).sum()) and ev.D == 5
    f = hk.fit_mle(ev, kernel_tie="shared", n_starts=1)
    phi = hk.branching_matrix(f.params)
    # limit and market orders arrive at constant Poisson rates in the model, so their own-type excitation should be near zero; the fitted cross terms mostly reflect the book's state dependence (cancellation
    # follows the number of resting orders; market orders that find no liquidity are dropped), which a stationary Hawkes model without the book state can only express as excitation
    assert all(phi[i, i] < 0.15 for i in (0, 1, 3, 4)) and f.branching_ratio < 0.99


def test_intensity_order_flow_table_joins_existing_tools_without_looking_ahead():
    lob = simulate_lob(n_events=2500, seed=2)
    ev = ha.lob_frame_to_events(lob)
    p = hk.fit_mle(ev, kernel_tie="shared", n_starts=1).params
    tab = ha.intensity_order_flow_table(lob, ev, p, bin_width=2.0)
    assert tab["n_bins"] > 50 and set(tab["table"]) >= {"intensity_market", "ofi", "signed_volume", "dmid", "spread"} and tab["kyle_lambda"] is not None
    # intensity at a bin start is invariant to the future: truncating the events at the bin start gives the same value
    q = np.array(tab["table"]["t"])[20]
    assert hk.intensity_at(ev.truncate(q - 1e-9), p, [q])[0, 3:].sum() == pytest.approx(np.array(tab["table"]["intensity_market"])[20], rel=1e-6)


def test_intensity_scaled_impact_adapter_scales_the_existing_model_only_above_average_intensity():
    base = ImpactModel(kind="sqrt", y=0.5, default_adv=1e6, default_sigma=0.02)
    calm, busy = ha.intensity_scaled_impact(base, 0.8, 0.5), ha.intensity_scaled_impact(base, 2.0, 0.5)
    assert calm.y == base.y and busy.y == pytest.approx(0.75)
    assert busy.impact_price(100.0, 10000, 1e6, 0.02) == pytest.approx(1.5 * base.impact_price(100.0, 10000, 1e6, 0.02))
    assert ha.intensity_scaled_impact(ImpactModel(kind="none"), 3.0).kind == "none"
    with pytest.raises(ValueError):
        ha.intensity_scaled_impact(base, -1.0)


def test_execution_study_twap_matches_the_exact_origin_based_expected_cost_and_has_a_discrete_ac_benchmark():
    r = ha.execution_timing_study(n_paths=600, seed=7)
    pl = r["scenarios"]["placebo"]
    exact = r["exact_twap_expected_shortfall_without_flow"]
    assert abs(pl["twap"]["mean_shortfall"] - exact) < 4 * pl["twap"]["sd"] / np.sqrt(600)
    ac = pl["ac_discrete"]
    assert ac["sd"] < pl["twap"]["sd"] and ac["minus_twap"]["mean"] > -4 * ac["minus_twap"]["se"]            # front-loading cuts risk and (convexity) costs more on average than the even schedule when there is no drift
