"""Independent verification of the Hawkes applications: forecasts against the closed-form conditional expectation of the univariate exponential process, point-in-time behaviour of every forecast and
strategy input (the future is rewritten and the outputs must not move), score additivity, and the structure of the market-making / execution studies (common random numbers, TWAP arm identity,
negative results reported as such)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from src.microstructure import hawkes as hk
from src.microstructure import hawkes_apps as ha
from src.microstructure import hawkes_sim as hs

warnings.filterwarnings("ignore")
P1 = hk.HawkesParams.simple([0.5], [[0.5]], 4.0)


def _rewrite_future(ev: hk.EventData, t_cut: float, seed: int = 1) -> hk.EventData:
    rng = np.random.default_rng(seed)
    new = [np.r_[t[t <= t_cut], np.sort(rng.uniform(t_cut + 1e-6, ev.T, max(len(t[t > t_cut]) * 3, 5)))] for t in ev.times]
    return hk.EventData(new, ev.T, None, ev.names, ev.source)


# ============================================================================================================================================== forecast = closed form
def test_forecast_intensity_matches_the_closed_form_conditional_mean_of_the_univariate_process():
    ev = hs.simulate_cluster(P1, 60.0, seed=3)
    t0, h = 40.0, 3.0
    mu, a, b = 0.5, 0.5, 4.0
    lam_inf = mu / (1 - a)
    s = ev.times[0][ev.times[0] <= t0]
    lam0 = mu + a * b * float(np.exp(-b * (t0 - s)).sum())
    fc = ha.forecast_intensity(ev, P1, t0, h, 31)
    sg = np.array(fc["s"])
    want = lam_inf + (lam0 - lam_inf) * np.exp(-b * (1 - a) * sg)
    assert np.allclose(np.array(fc["mean_intensity"])[:, 0], want, rtol=1e-8)
    exp_count = lam_inf * h + (lam0 - lam_inf) * (1 - math.exp(-b * (1 - a) * h)) / (b * (1 - a))
    assert fc["expected_counts"][0] == pytest.approx(exp_count, rel=1e-7)
    assert fc["current_intensity"][0] == pytest.approx(lam0, rel=1e-9)


def test_simulation_from_the_observed_state_matches_the_analytic_conditional_count_mean():
    ev = hs.simulate_cluster(P1, 60.0, seed=4)
    t0, h = 40.0, 3.0
    fc = ha.forecast_intensity(ev, P1, t0, h, 31)
    pb = ha.burst_probability(ev, P1, t0, h, count_threshold=1, n_sims=1500, seed=5)
    counts = []
    R0 = ha.decayed_states(ev.truncate(t0), P1, [t0])[0]
    for k in range(600):
        e = hs.simulate_hawkes(P1, t0 + h, seed=900 + k, R0=R0, t0=t0)
        counts.append(e.n)
    counts = np.array(counts, float)
    se = counts.std(ddof=1) / math.sqrt(len(counts))
    assert abs(counts.mean() - fc["expected_counts"][0]) < 4 * se
    assert abs(pb["mean_count"] - fc["expected_counts"][0]) < 4 * counts.std(ddof=1) / math.sqrt(1500)


def test_forecast_and_burst_probability_ignore_everything_after_the_origin():
    ev = hs.simulate_cluster(P1, 80.0, seed=6)
    ev2 = _rewrite_future(ev, 40.0)
    a = ha.forecast_intensity(ev, P1, 40.0, 3.0, 20)
    b = ha.forecast_intensity(ev2, P1, 40.0, 3.0, 20)
    assert np.allclose(a["mean_intensity"], b["mean_intensity"], atol=1e-12)
    pa = ha.burst_probability(ev, P1, 40.0, 3.0, 4, n_sims=100, seed=1)
    pb = ha.burst_probability(ev2, P1, 40.0, 3.0, 4, n_sims=100, seed=1)
    assert pa["probability"] == pb["probability"] and pa["mean_count"] == pb["mean_count"]


def test_count_forecast_at_an_origin_does_not_depend_on_later_events():
    ev = hs.simulate_cluster(P1, 120.0, seed=7)
    ev2 = _rewrite_future(ev, 80.0)                                                        # change only events after the third origin
    a = ha.forecast_evaluation(ev, P1, 60.0, 10.0)
    b = ha.forecast_evaluation(ev2, P1, 60.0, 10.0)
    assert a["origins"][:2] == b["origins"][:2]
    assert np.allclose(a["components"]["type0"]["forecast"][:2], b["components"]["type0"]["forecast"][:2], atol=1e-12)
    assert a["components"]["type0"]["realised"][:2] == b["components"]["type0"]["realised"][:2]


# ============================================================================================================================================== predictive scores
def test_block_log_predictive_likelihoods_add_up_to_the_conditional_likelihood_of_the_test_segment():
    ev = hs.simulate_cluster(P1, 200.0, seed=8)
    models = {"hawkes": (P1, None), "poisson": (ha.poisson_benchmark_params(ev, 140.0), None)}
    sc = ha.predictive_scores(ev, models, 140.0)
    for name, (p, _) in models.items():
        whole = hk.loglik(ev, p, None, t_start=140.0)
        assert sc["models"][name]["loglik"] == pytest.approx(whole, abs=1e-8)


def test_benchmark_models_are_fitted_only_on_events_before_the_split():
    ev = hs.simulate_cluster(hk.HawkesParams.simple([0.5, 0.5], [[0.3, 0.1], [0.1, 0.3]], 4.0), 200.0, seed=9)
    ev2 = _rewrite_future(ev, 140.0)
    a, b = ha.fit_benchmarks(ev, 140.0), ha.fit_benchmarks(ev2, 140.0)
    for k in ("poisson", "hawkes"):
        assert np.allclose(a[k][0].alpha, b[k][0].alpha) and np.allclose(a[k][0].mu, b[k][0].mu)


def test_hawkes_beats_poisson_on_log_predictive_likelihood_out_of_sample_when_the_data_are_clustered():
    gains = []
    for r in range(8):
        ev = hs.simulate_cluster(hk.HawkesParams.simple([0.5], [[0.6]], 4.0), 300.0, seed=100 + r)
        m = ha.fit_benchmarks(ev, 210.0)
        gains.append(ha.predictive_scores(ev, {k: v for k, v in m.items()}, 210.0)["models"]["hawkes"]["gain_per_event"])
    gains = np.array(gains)
    assert gains.mean() > 4 * gains.std(ddof=1) / math.sqrt(len(gains)) and gains.mean() > 0.02


def test_hawkes_does_not_beat_poisson_on_poisson_data_no_spurious_predictive_skill():
    gains = []
    for r in range(10):
        rng = np.random.default_rng(300 + r)
        ev = hk.EventData([np.sort(rng.uniform(0, 300.0, rng.poisson(0.9 * 300.0)))], 300.0)
        m = ha.fit_benchmarks(ev, 210.0)
        gains.append(ha.predictive_scores(ev, m, 210.0)["models"]["hawkes"]["gain_per_event"])
    gains = np.array(gains)
    assert gains.mean() < 0.01                                                              # a fitted-excitation model may lose slightly out of sample, it must not 'win' on a Poisson world


# ============================================================================================================================================== strategy inputs are causal
def test_market_making_decision_inputs_use_only_events_strictly_before_each_decision_time():
    w = ha.FlowWorld()
    ev = w.flow(30.0, 3)
    grid = np.arange(300) * 0.1
    lam, cnt = ha._impact_drift_forecast(ev, w.params, grid, 0.5)
    ev2 = _rewrite_future(ev, 10.0, seed=2)
    ev2 = hk.EventData(ev2.times, ev2.T, None, ev2.names)
    lam2, cnt2 = ha._impact_drift_forecast(ev2, w.params, grid, 0.5)
    k = int(np.searchsorted(grid, 10.0, side="right"))
    assert np.allclose(lam[:k], lam2[:k], atol=1e-12) and np.allclose(cnt[:k], cnt2[:k], atol=1e-12)
    assert not np.allclose(lam[k + 20:], lam2[k + 20:])


def test_an_event_exactly_at_a_decision_time_is_not_seen_by_that_decision():
    w = ha.FlowWorld()
    ev = hk.EventData([np.array([1.0]), np.array([])], 5.0, None, ["market_sell", "market_buy"])
    lam, cnt = ha._impact_drift_forecast(ev, w.params, np.array([0.5, 1.0, 1.5]), 0.5)
    assert lam[1, 0] == pytest.approx(w.params.mu[0, 0])                                  # the event at t = 1.0 does not excite the decision at t = 1.0
    assert lam[2, 0] > w.params.mu[0, 0]


def test_execution_study_twap_arm_matches_the_existing_implementation_shortfall_and_negative_results_are_reported():
    r = ha.execution_timing_study(n_paths=60, seed=11)
    assert set(r["scenarios"]) == {"placebo", "depletion_only", "information_only", "both"}
    for sc in r["scenarios"].values():
        for k in ("avoid_intensity", "accelerate_adverse"):
            d = sc[k]["minus_twap"]
            assert set(d) >= {"mean", "se", "share_paths_cheaper"} and d["se"] > 0
    # in the placebo no rule can gain: the convexity penalty makes unequal slices cost more
    pl = r["scenarios"]["placebo"]
    for k in ("avoid_intensity", "accelerate_adverse"):
        assert pl[k]["minus_twap"]["mean"] > -3 * pl[k]["minus_twap"]["se"]
    # analytic TWAP shortfall per share in the placebo: temporary eta x / tau per share, permanent gamma x per previously sold slice
    n, shares, eta, gp, tau = 20, 100.0, 0.02, 0.0005, 1.0
    x = shares / n
    analytic = (n * x * eta * x / tau + gp * x * x * sum(range(n))) / shares
    assert analytic == pytest.approx(0.12375, abs=1e-12)
    r0 = ha.execution_timing_study(n_paths=20, seed=3, world=ha.FlowWorld(iota=0.0, sigma=1e-9))          # no diffusion: the placebo TWAP shortfall is deterministic
    assert r0["scenarios"]["placebo"]["twap"]["mean_shortfall"] == pytest.approx(analytic, abs=1e-6)
    assert r0["scenarios"]["placebo"]["twap"]["sd"] < 1e-6


# ============================================================================================================================================== adapters
def test_trades_to_events_signs_follow_the_tick_rule_and_lee_ready_and_drop_the_undefined_first_trade():
    t = [0.0, 1.0, 2.0, 3.0, 4.0]
    px = [10.0, 10.1, 10.1, 10.0, 10.05]
    ev = ha.trades_to_events(t, px, size=[1, 2, 3, 4, 5], T=5.0)
    # tick rule: first undefined (dropped); +, + (unchanged keeps the previous sign), -, +  -> buys at 1,2,4 ; sells at 3
    assert ev.names == ["market_sell", "market_buy"] and ev.source == "user_file"
    assert np.allclose(ev.times[1], [1.0, 2.0, 4.0]) and np.allclose(ev.times[0], [3.0])
    assert np.allclose(ev.marks[1], [2, 3, 5]) and np.allclose(ev.marks[0], [4])
    lr = ha.trades_to_events(t, [10.02, 9.98, 10.0, 10.04, 9.99], bid=[10.0] * 5, ask=[10.04] * 5, T=5.0)       # quotes 10.00/10.04, mid 10.02
    # mid 10.02: the first trade is AT the mid and has no previous trade (undefined, dropped); 9.98 and 10.00 and 9.99 are below the mid (sells); 10.04 above (buy)
    assert np.allclose(lr.times[0], [1.0, 2.0, 4.0]) and np.allclose(lr.times[1], [3.0]) and lr.n == 4


def test_trades_to_events_refuses_unsorted_bad_signs_and_nonpositive_sizes():
    with pytest.raises(ValueError):
        ha.trades_to_events([1.0, 0.5], [1.0, 2.0], sign=[1, -1])
    with pytest.raises(ValueError):
        ha.trades_to_events([0.0, 1.0], [1.0, 2.0], sign=[1, 0])
    with pytest.raises(ValueError):
        ha.trades_to_events([0.0, 1.0], [1.0, 2.0], sign=[1, -1], size=[1.0, 0.0])
    with pytest.raises(ValueError):
        ha.trades_to_events([0.0, 1.0], [1.0, 2.0, 3.0], sign=[1, -1])


def test_intensity_order_flow_table_uses_only_events_before_each_bin_start():
    from src.microstructure.lob import simulate_lob

    lob = simulate_lob(n_events=700, seed=3)
    ev = ha.lob_frame_to_events(lob)
    f = hk.fit_mle(ev, "exp", n_starts=1, max_branching=0.99)
    out = ha.intensity_order_flow_table(lob, ev, f.params, 2.0)
    tab = out["table"]
    for k in (3, 8, 15):
        t0 = tab["t"][k]
        lam = hk.intensity_at(ev.truncate(t0), f.params, [t0])[0]                          # the intensity computed from the past only
        assert tab["intensity_market"][k] == pytest.approx(float(lam[[3, 4]].sum()), rel=1e-5, abs=1e-6)
    assert "predictive" in out["note"] and out["n_bins"] > 10


def test_intensity_scaled_impact_is_monotone_neutral_below_average_and_does_not_mutate_the_model():
    from src.engine.costs import ImpactModel

    m = ImpactModel("sqrt", y=0.5)
    assert ha.intensity_scaled_impact(m, 0.7, 0.5).y == pytest.approx(0.5)
    assert ha.intensity_scaled_impact(m, 3.0, 0.5).y == pytest.approx(0.5 * (1 + 0.5 * 2.0))
    assert m.y == 0.5
    with pytest.raises(ValueError):
        ha.intensity_scaled_impact(m, -1.0)
