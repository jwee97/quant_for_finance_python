"""Impact (Almgren-Chriss exact discrete form, Obizhaeva-Wang, Kyle), implementation-shortfall attribution that sums exactly, and participation limits (S19.0.05-07, .10, .11, .24)."""

from __future__ import annotations

import numpy as np
import pytest

from src.execution_sim import attribution as at
from src.execution_sim import impact as im
from src.execution_sim.participation import pov_schedule
from src.microstructure import execution as mx


# ---------------------------------------------------------------------------------------------------------------------------- Almgren-Chriss
def params(**kw):
    base = dict(X=1e5, T=5.0, N=20, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=1e-6)
    base.update(kw)
    return im.ACParams(**base)


def test_the_closed_form_optimal_schedule_equals_the_direct_solution_of_the_first_order_conditions():
    for lam in (0.0, 1e-7, 1e-6, 1e-5, 1e-4):
        p = params(lam=lam)
        assert np.abs(im.ac_optimal(p) - im.ac_optimal_numeric(p)).max() / p.X < 1e-9, lam


def test_the_optimal_schedule_has_the_lowest_objective_among_perturbations_and_beats_twap_when_risk_averse():
    p = params(lam=1e-5)
    x = im.ac_optimal(p)
    best = im.ac_cost(p, x)["objective"]
    rng = np.random.default_rng(0)
    for _ in range(40):
        y = x.copy()
        y[1:-1] += rng.normal(0, 0.02 * p.X, p.N - 1)
        assert im.ac_cost(p, y)["objective"] >= best - 1e-6
    assert best < im.ac_cost(p, im.twap(p))["objective"]


def test_without_risk_aversion_the_optimum_is_twap_and_more_risk_aversion_front_loads_the_sale():
    p0 = params(lam=0.0)
    assert np.allclose(im.ac_optimal(p0), im.twap(p0))
    first = [im.ac_trades(im.ac_optimal(params(lam=l)))[0] for l in (1e-7, 1e-6, 1e-5)]
    assert first[0] < first[1] < first[2]


def test_expected_cost_matches_the_papers_form_and_the_origin_split_adds_up_exactly():
    p = params()
    for x in (im.ac_optimal(p), im.twap(p)):
        c = im.ac_cost(p, x)
        assert c["expected_cost"] == pytest.approx(c["paper_form"], rel=1e-12)
        assert c["expected_cost"] == pytest.approx(c["permanent"] + c["temporary_fixed"] + c["temporary_linear"], rel=1e-14)


def test_hand_computed_two_step_example():
    """X = 100, N = 2, tau = 1, gamma = 0.01, eta = 0.5, eps = 0.1, sell 60 then 40: permanent = 0.5 * 0.01 * (100^2 - 60^2 - 40^2) = 24, fixed = 0.1 * 100 = 10, linear = 0.5 * (3600 + 1600) = 2600."""
    p = im.ACParams(X=100, T=2, N=2, sigma=1.0, gamma=0.01, eta=0.5, eps=0.1, lam=0.0)
    c = im.ac_cost(p, np.array([100.0, 40.0, 0.0]))
    assert c["permanent"] == pytest.approx(24.0) and c["temporary_fixed"] == pytest.approx(10.0) and c["temporary_linear"] == pytest.approx(2600.0)
    assert c["variance"] == pytest.approx(1.0 * 1.0 * 40.0 ** 2)


def test_simulation_reproduces_expected_cost_and_standard_deviation_and_the_pathwise_identity_is_exact():
    p = params(lam=1e-6)
    x = im.ac_optimal(p)
    exact = im.ac_cost(p, x)
    s = im.simulate_ac(p, x, 200_000, seed=7)
    assert abs(s["mean"] - exact["expected_cost"]) < 4 * s["se"]
    assert s["std"] == pytest.approx(exact["std"], rel=0.02)
    assert s["identity_gap"] < 1e-6                                                       # shortfall from received prices = noise + permanent + temporary, path by path (float64 on 1e7 values)
    assert float(np.mean(s["permanent"])) == pytest.approx(exact["permanent"], rel=1e-12) and float(np.mean(s["temporary"])) == pytest.approx(exact["temporary_fixed"] + exact["temporary_linear"], rel=1e-12)
    assert abs(float(s["noise"].mean())) < 4 * float(s["noise"].std() / np.sqrt(len(s["noise"])))


def test_permanent_cost_is_schedule_independent_only_in_the_continuous_limit():
    """With linear permanent impact the origin-based permanent cost is gamma/2 (X^2 - sum n^2): it differs between schedules at finite N and tends to gamma X^2 / 2 as N grows."""
    p = params(N=10)
    a, b = im.ac_cost(p, im.twap(p))["permanent"], im.ac_cost(p, im.ac_optimal(params(N=10, lam=1e-4)))["permanent"]
    assert a != pytest.approx(b, rel=1e-6)
    big = params(N=2000, gamma=1e-8, eta=1e-5)
    assert im.ac_cost(big, im.twap(big))["permanent"] == pytest.approx(im.ac_cost(big, im.twap(big))["permanent_continuous_limit"], rel=1e-3)


def test_the_continuous_formula_in_the_platform_microstructure_module_agrees_with_the_exact_one_as_the_step_shrinks_and_not_before():
    """src/microstructure/execution.py uses kappa = sqrt(lam sigma^2 / eta) and eta in place of eta~: the exact discrete optimum differs at N = 5 and agrees as N grows. A finding to record, not a defect to hide."""
    gaps = []
    for N in (5, 50, 500):
        p = params(N=N, gamma=0.0, eta=2.5e-6, lam=1e-5)
        old = mx.almgren_chriss_schedule(p.X, p.T, N, p.sigma, p.eta, p.lam)["holdings"].to_numpy()
        gaps.append(np.abs(old - im.ac_optimal(p)).max() / p.X)
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-3 and gaps[0] > 1e-4


def test_the_platform_expected_cost_omits_the_permanent_discretisation_term_by_exactly_half_gamma_sum_n_squared():
    p = params(N=10, gamma=1e-6, eta=1e-5, eps=0.0)
    x = im.twap(p)
    sched = mx.almgren_chriss_schedule(p.X, p.T, p.N, p.sigma, p.eta, 0.0)
    old = mx.expected_cost_and_variance(sched, p.sigma, p.eta, p.gamma, exact_permanent=False)["expected_cost"]      # the legacy value; the default is now the exact origin-based cost (M1 fix)
    n = im.ac_trades(x)
    assert im.ac_cost(p, x)["expected_cost"] - old == pytest.approx(-0.5 * p.gamma * float((n ** 2).sum()), rel=1e-9)


def test_parameters_that_make_trading_profitable_are_refused():
    with pytest.raises(ValueError, match="eta~"):
        im.ACParams(X=1, T=1, N=1, sigma=1, gamma=10.0, eta=1.0)
    with pytest.raises(ValueError):
        im.ACParams(X=-1, T=1, N=2, sigma=1, gamma=0, eta=1)
    with pytest.raises(ValueError):
        im.ac_cost(params(), np.array([1.0, 0.0]))


# ---------------------------------------------------------------------------------------------------------------------------- Obizhaeva-Wang and Kyle
def test_ow_cost_by_hand_for_two_blocks():
    """Buy 10 at t=0 and 10 at t=1 with q = 100, rho = ln 2: deviation after the first is 0.1, decays to 0.05; cost = 10 * 10/200 + 10 * (0.05 + 10/200) = 0.5 + 1.0."""
    assert im.ow_cost([0.0, 1.0], [10.0, 10.0], 100.0, float(np.log(2))) == pytest.approx(1.5)


def test_ow_optimum_equals_the_quadratic_programme_the_closed_form_and_the_continuous_limit():
    X, T, q, rho = 1e5, 1.0, 1e6, 5.0
    r = im.ow_optimal(X, T, 400, q, rho)
    assert r["ones_Einv_ones"] == pytest.approx(r["closed_form_S"], rel=1e-9)
    assert r["shares"].sum() == pytest.approx(X) and r["cost"] == pytest.approx(im.ow_cost(r["times"], r["shares"], q, rho), rel=1e-9)
    assert r["cost"] == pytest.approx(r["continuous"]["cost"], rel=2e-3)
    rng = np.random.default_rng(0)
    for _ in range(30):                                                                       # no perturbation that keeps the total does better
        d = rng.normal(0, 0.01 * X, len(r["shares"]))
        d -= d.mean()
        assert im.ow_cost(r["times"], r["shares"] + d, q, rho) >= r["cost"] - 1e-6
    half_slice = r["continuous"]["rate"] * (T / 400) / 2.0                                    # an end date also carries half of the neighbouring slice of the continuous rate
    assert r["shares"][0] == pytest.approx(r["continuous"]["initial_block"] + half_slice, rel=5e-4) and r["shares"][-1] == pytest.approx(r["continuous"]["final_block"] + half_slice, rel=5e-4)
    assert r["shares"][200] == pytest.approx(r["continuous"]["rate"] * T / 400, rel=5e-3)               # in between: the constant rate


def test_ow_optimum_beats_even_slicing_and_a_single_block_and_resilience_lowers_the_cost():
    X, T, q = 1e5, 1.0, 1e6
    t = np.linspace(0, T, 51)
    even = np.full(51, X / 51)
    opt = im.ow_optimal(X, T, 50, q, 5.0)["cost"]
    assert opt < im.ow_cost(t, even, q, 5.0) < im.ow_cost([0.0], [X], q, 5.0)
    assert im.ow_optimal(X, T, 50, q, 20.0)["cost"] < opt


def test_kyle_lambda_is_recovered_by_regressing_value_on_order_flow_and_the_insider_earns_its_theoretical_profit():
    r = im.simulate_kyle(1.0, 2.0, 2_000_000, seed=3)
    assert abs(r["slope"] - r["lambda"]) < 4 * r["se"] and r["lambda"] == 0.25
    assert r["insider_profit"] == pytest.approx(r["insider_profit_theory"], rel=0.02)
    with pytest.raises(ValueError):
        im.kyle_lambda(0.0, 1.0)


def test_square_root_impact_by_hand():
    assert im.sqrt_impact_bps(100.0, 10_000.0, 0.02, 0.5) == pytest.approx(1e4 * 0.5 * 0.02 * 0.1)
    assert im.sqrt_impact_bps(0.0, 1.0, 0.02) == 0.0
    with pytest.raises(ValueError):
        im.sqrt_impact_bps(1.0, 0.0, 0.01)


# ---------------------------------------------------------------------------------------------------------------------------- implementation shortfall
def test_shortfall_by_hand_a_buy_with_delay_impact_spread_and_an_unfilled_part():
    """Buy 100 decided at 100.00, arrival 100.10, fills 40 @ 100.30 (mid 100.25) and 30 @ 100.60 (mid 100.50), end price 101, fee 2. Delay 70 * 0.10 = 7; move 40 * 0.15 + 30 * 0.40 = 18; execution 40 * 0.05 + 30 * 0.10 = 5;
    opportunity 30 * 1.00 = 30; fees 2. Total 62; check: paper 100 * 1 = 100; actual = 70 * 101 - (40 * 100.30 + 30 * 100.60) - 2 = 7070 - 7030 - 2 = 38; IS = 62."""
    o = at.ParentOrder(1, 100, 100.0, 100.10, 101.0, 2.0)
    r = at.implementation_shortfall(o, [40, 30], [100.30, 100.60], [100.25, 100.50])
    assert r["parts"] == pytest.approx({"delay": 7.0, "market_move": 18.0, "execution": 5.0, "opportunity": 30.0, "fees": 2.0})
    assert r["total"] == pytest.approx(62.0) and r["gap"] == pytest.approx(0.0, abs=1e-9) and r["paper_pnl"] == pytest.approx(100.0) and r["actual_pnl"] == pytest.approx(38.0)
    assert r["fill_rate"] == pytest.approx(0.7)


def test_shortfall_parts_sum_exactly_for_random_buys_sells_partial_and_no_fills():
    rng = np.random.default_rng(1)
    for _ in range(300):
        side = int(rng.choice([-1, 1]))
        Q = float(rng.uniform(10, 1000))
        pd_, pa, pe = rng.uniform(20, 200, 3)
        n = int(rng.integers(0, 6))
        sizes = rng.uniform(0.1, 1.0, n)
        sizes = sizes / sizes.sum() * Q * rng.uniform(0, 1) if n else sizes
        prices = rng.uniform(20, 200, n)
        mids = rng.uniform(20, 200, n)
        o = at.ParentOrder(side, Q, float(pd_), float(pa), float(pe), float(rng.uniform(0, 5)))
        r = at.implementation_shortfall(o, sizes, prices, mids)
        assert abs(r["gap"]) < 1e-8 * max(1.0, abs(r["total"]))
        assert r["total"] == pytest.approx(r["paper_pnl"] - r["actual_pnl"], abs=1e-8)


def test_a_sell_mirrors_a_buy_and_a_frictionless_fill_at_the_decision_price_costs_nothing():
    buy = at.implementation_shortfall(at.ParentOrder(1, 10, 50.0, 50.0, 52.0), [10], [50.0], [50.0])
    sell = at.implementation_shortfall(at.ParentOrder(-1, 10, 50.0, 50.0, 48.0), [10], [50.0], [50.0])
    assert buy["total"] == pytest.approx(0.0) and sell["total"] == pytest.approx(0.0)
    worse = at.implementation_shortfall(at.ParentOrder(-1, 10, 50.0, 50.0, 50.0), [10], [49.5], [50.0])
    assert worse["parts"]["execution"] == pytest.approx(5.0) and worse["total"] == pytest.approx(5.0)


def test_a_counterfactual_path_splits_the_market_move_into_drift_and_own_impact_exactly():
    o = at.ParentOrder(1, 100, 100.0, 100.0, 100.5)
    r = at.implementation_shortfall(o, [50, 50], [100.3, 100.7], [100.2, 100.6], counterfactual_mids=[100.1, 100.2])
    sp = r["market_move_split"]
    assert sp["market_drift"] == pytest.approx(50 * 0.1 + 50 * 0.2) and sp["own_impact"] == pytest.approx(50 * 0.1 + 50 * 0.4) and sp["gap"] == pytest.approx(0.0, abs=1e-12)


def test_shortfall_simulated_on_the_ac_price_process_has_the_expected_total_and_the_split_matches():
    """The attribution run on the Almgren-Chriss simulation: total shortfall of a SELL measured against the decision price equals the AC cost (the decision price is S_0; arrival = S_0; the fills are at S~_k)."""
    p = params(N=10, lam=1e-6)
    x = im.ac_optimal(p)
    n = im.ac_trades(x)
    rng = np.random.default_rng(5)
    totals = []
    for _ in range(4000):
        S, fills, mids = 100.0, [], []
        for k in range(p.N):
            mids.append(S)
            fills.append(S - (p.eps + p.eta / p.tau * n[k]))
            S = S + p.sigma * np.sqrt(p.tau) * rng.standard_normal() - p.gamma * n[k]
        r = at.implementation_shortfall(at.ParentOrder(-1, p.X, 100.0, 100.0, S), n, fills, mids)
        assert abs(r["gap"]) < 1e-6
        totals.append(r["total"] - r["parts"]["opportunity"])
    # with everything filled the opportunity term is zero and the total is the AC shortfall evaluated at the end price; its mean is the AC expected cost plus the price the unsold inventory would have had (none): compare means
    assert abs(np.mean(totals) - im.ac_cost(p, x)["expected_cost"]) < 4 * np.std(totals) / np.sqrt(len(totals)) + 1.0


def test_benchmark_slippage_and_spread_decomposition_by_hand():
    s = at.benchmark_slippage(1, [10, 30], [100.1, 100.3], 100.0)
    assert s["average_fill_price"] == pytest.approx(100.25) and s["bps"] == pytest.approx(25.0)
    assert at.benchmark_slippage(-1, [10], [99.9], 100.0)["bps"] == pytest.approx(10.0)
    d = at.spread_decomposition([1, -1], [100.05, 99.95], [100.0, 100.0], [100.03, 99.99])
    assert d["effective"] == pytest.approx([0.05, 0.05]) and d["realised"] == pytest.approx([0.02, 0.04]) and d["impact"] == pytest.approx([0.03, 0.01]) and d["gap"] < 1e-12
    assert at.interval_vwap([10, 20], [1, 3]) == pytest.approx(17.5)
    for bad in (lambda: at.benchmark_slippage(2, [1], [1], 1), lambda: at.benchmark_slippage(1, [], [], 1), lambda: at.ParentOrder(1, -1, 1, 1, 1)):
        with pytest.raises(ValueError):
            bad()


def test_fills_beyond_the_intended_quantity_are_refused():
    with pytest.raises(ValueError, match="exceed"):
        at.implementation_shortfall(at.ParentOrder(1, 10, 1.0, 1.0, 1.0), [11], [1.0], [1.0])


def test_slippage_models():
    assert at.fixed_slippage_price(100.0, 5.0, 1) == pytest.approx(100.05) and at.fixed_slippage_price(100.0, 5.0, -1) == pytest.approx(99.95)
    d = at.delay_slippage(0.01, 0.2, 4.0, 1)
    assert d["expected"] == pytest.approx(0.04) and d["std"] == pytest.approx(0.4) and at.delay_slippage(0.01, 0.2, 4.0, -1)["expected"] == pytest.approx(-0.04)
    rng = np.random.default_rng(0)                                                           # the formula against a simulated drifting price
    moves = 0.01 * 4.0 + 0.2 * np.sqrt(4.0) * rng.standard_normal(200_000)
    assert moves.mean() == pytest.approx(0.04, abs=0.005) and moves.std() == pytest.approx(0.4, rel=0.01)


# ---------------------------------------------------------------------------------------------------------------------------- participation and volume limits
def test_pov_children_never_exceed_the_rate_the_session_limit_or_the_remainder_and_lots_round_down():
    rng = np.random.default_rng(2)
    for _ in range(200):
        v = rng.integers(0, 5000, int(rng.integers(1, 20))).astype(float)
        rate = float(rng.uniform(0.01, 0.5))
        lot = float(rng.choice([1, 10, 100]))
        Q = float(rng.integers(1, 20000))
        adv = float(rng.integers(1000, 50000))
        share = rng.choice(["total", "others"])
        r = pov_schedule(Q, v, rate, lot, share, 0.2, adv)
        mult = rate / (1 - rate) if share == "total" else rate
        assert np.all(r.children <= mult * v + 1e-9) and r.children.sum() <= Q + 1e-9 and r.children.sum() <= 0.2 * adv + 1e-9
        assert np.allclose(r.children % lot, 0.0) or np.allclose((r.children % lot), lot)
        assert r.unfilled == pytest.approx(Q - r.children.sum()) and np.all(np.diff(r.cumulative) >= 0)
        if share == "total":
            assert np.all(r.children <= rate * (v + r.children) + 1e-9)                    # our share of the interval's total volume is at most the rate


def test_pov_known_answers():
    r = pov_schedule(1000, [500, 800, 1200, 300], 0.1, lot=10)
    assert r.children.tolist() == [50, 80, 130, 30] and r.unfilled == 710 and r.completed_at is None and set(r.binding) == {"rate"}
    r = pov_schedule(100, [500, 800, 1200, 300], 0.1, lot=10)
    assert r.children.tolist() == [50, 50, 0, 0] and r.completed_at == 1 and r.unfilled == 0
    r = pov_schedule(10_000, [10_000] * 4, 0.5, lot=1, share="others", max_adv_share=0.05, adv=40_000)
    assert r.cumulative[-1] == 2000 and "volume_limit" in r.binding


def test_pov_does_not_look_ahead_the_rewritten_future_leaves_earlier_children_unchanged():
    rng = np.random.default_rng(4)
    v = rng.integers(100, 5000, 12).astype(float)
    for basis in ("concurrent", "prior"):
        a = pov_schedule(3000, v, 0.1, 10, basis=basis)
        v2 = v.copy()
        v2[7:] = rng.integers(100, 9000, 5)
        b = pov_schedule(3000, v2, 0.1, 10, basis=basis)
        assert np.array_equal(a.children[:7], b.children[:7]), basis
    prior = pov_schedule(3000, v, 0.1, 10, basis="prior")
    assert prior.children[0] == 0.0                                                         # nothing is known before the first interval


def test_pov_inputs_are_validated():
    for bad in (dict(quantity=0, volumes=[1], rate=0.1), dict(quantity=1, volumes=[-1], rate=0.1), dict(quantity=1, volumes=[1], rate=0.0), dict(quantity=1, volumes=[1], rate=1.0), dict(quantity=1, volumes=[1], rate=0.1, max_adv_share=0.1)):
        with pytest.raises(ValueError):
            pov_schedule(**bad)
