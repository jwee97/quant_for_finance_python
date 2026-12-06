"""The simulated limit order book: price-time priority, partial fills, order lifecycle, latency, queue position and its estimators (S19.0.01-03, .08, .09). Statistical claims use Wilson / normal intervals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.execution_sim.book import (ASK, BID, LEGAL, BookError, ExecutionSimulator, Latency, LimitOrderBook, QueueTracker, ZIParams)
from src.execution_sim.studies import latency_sweep, market_order_study, passive_fill_study, queue_estimator_study
from src.microstructure.lob import simulate_lob
from src.validation.sequential_sim import wilson


# ---------------------------------------------------------------------------------------------------------------------------- the book itself
def scripted() -> LimitOrderBook:
    b = LimitOrderBook()
    b.add_limit(ASK, 101, 10, "bg", 0.0)
    b.add_limit(ASK, 101, 5, "bg", 0.0)
    b.add_limit(ASK, 102, 20, "bg", 0.0)
    b.add_limit(BID, 99, 7, "bg", 0.0)
    return b


def test_price_time_priority_a_market_order_takes_the_best_price_then_the_oldest_order():
    b = scripted()
    trades, left, _ = b.add_market(BID, 12, "own", 1.0)
    assert left == 0 and [(t.price, t.size) for t in trades] == [(101, 10), (101, 2)]
    assert b.level_size(ASK, 101) == 3 and b.best_ask == 101
    b.check()


def test_a_marketable_limit_order_executes_what_crosses_and_rests_the_remainder_at_its_price():
    b = scripted()
    rest, trades, left = b.add_limit(BID, 101, 20, "own", 1.0)
    assert sum(t.size for t in trades) == 15 and all(t.price == 101 for t in trades) and left == 5
    assert rest.price == 101 and rest.size == 5 and b.best_bid == 101 and b.best_ask == 102
    b.check()


def test_a_market_order_larger_than_the_book_leaves_the_rest_unfilled_and_the_book_empty_on_that_side():
    b = scripted()
    trades, left, _ = b.add_market(BID, 100, "own", 1.0)
    assert sum(t.size for t in trades) == 35 and left == 65 and b.best_ask is None
    b.check()


def test_queue_ahead_is_the_exact_size_of_the_orders_that_joined_earlier_and_cancels_ahead_move_the_order_up():
    b = scripted()
    mine, _, _ = b.add_limit(BID, 99, 3, "own", 1.0)
    assert b.queue_ahead(mine.id) == 7
    first = next(iter(b.levels[BID][99])).id
    b.cancel(first)
    assert b.queue_ahead(mine.id) == 0
    b.add_limit(BID, 99, 4, "bg", 2.0)                                                 # a later order joins BEHIND
    assert b.queue_ahead(mine.id) == 0
    with pytest.raises(BookError):
        b.queue_ahead(10 ** 6)


def test_invalid_orders_are_refused_and_cancel_of_an_unknown_order_is_none():
    b = LimitOrderBook()
    for bad in (lambda: b.add_limit(BID, 100, 0, "x", 0.0), lambda: b.add_limit(BID, 100.5, 1, "x", 0.0), lambda: b.add_market(BID, -1, "x", 0.0)):
        with pytest.raises(BookError):
            bad()
    assert b.cancel(123) is None


def test_random_flow_never_breaks_the_book_invariants_and_the_flows_own_list_matches_the_book():
    sim = ExecutionSimulator(seed=11)
    for k in range(1, 40):
        sim.run_until(k * 2.0)
        sim.check()
    bg_in_book = {i for i, o in sim.book.orders.items() if o.owner == "bg"}
    assert set(sim.flow.bg) == bg_in_book and sim.book.best_bid < sim.book.best_ask


def test_the_orders_of_the_flow_obey_the_documented_model_the_same_spread_and_depth_as_the_platforms_aggregate_simulator():
    """The same zero-intelligence model as src/microstructure/lob.py with orders kept as objects: the mean spread agrees (one tick) and the mean touch size is of the same order."""
    spreads, sizes = [], []
    sim = ExecutionSimulator(seed=3)
    for k in range(1, 3001):
        sim.run_until(k * 1.0)
        spreads.append(sim.book.best_ask - sim.book.best_bid)
        sizes.append(sim.book.level_size(BID, sim.book.best_bid))
    ref = simulate_lob(n_events=sim.n_events, seed=3)
    assert abs(np.mean(spreads) - ref["spread"].mean()) < 0.05
    assert 0.5 < np.mean(sizes) / ref["bid_size"].mean() < 2.0


def test_the_simulation_is_reproducible_and_a_seed_changes_it():
    def run(seed):
        s = ExecutionSimulator(latency=Latency(data=0.1, submit=0.2), seed=seed)
        s.run_until(30)
        o = s.submit(BID, 3, "market")
        s.run_until(40)
        return o.avg_price, s.n_events, s.book.mid()
    assert run(5) == run(5) and run(5) != run(6)


# ---------------------------------------------------------------------------------------------------------------------------- our orders
def make_sim(latency=Latency(), depth=((101, 30), (102, 50), (103, 20))) -> ExecutionSimulator:
    sim = ExecutionSimulator(ZIParams(), latency, flow=False)
    for p, s in depth:
        sim.book.add_limit(ASK, p, s, "bg", 0.0)
    sim.book.add_limit(BID, 99, 40, "bg", 0.0)
    sim.snapshots.clear()
    sim._snap()                                                                          # the scripted book is the state at time 0
    return sim


def test_a_market_order_walks_the_book_with_partial_fills_and_the_average_price_is_the_volume_weighted_price():
    sim = make_sim()
    o = sim.submit(BID, 60, "market")
    sim.run_until(1.0)
    assert o.state == "filled" and o.filled == 60 and o.avg_price == pytest.approx((30 * 101 + 30 * 102) / 60)
    assert [f.size for f in o.fills] == [30, 30] and all(f.liquidity == "taker" for f in o.fills)
    sim.check()


def test_a_market_order_that_exhausts_the_book_is_cancelled_for_the_rest_and_the_identity_holds():
    sim = make_sim()
    o = sim.submit(BID, 130, "market")
    sim.run_until(1.0)
    assert o.state == "cancelled" and o.filled == 100 and o.cancelled_size == 30 and o.filled + o.cancelled_size == o.size
    assert o.avg_price == pytest.approx((30 * 101 + 50 * 102 + 20 * 103) / 100)
    assert [h[1] for h in o.history] == ["new", "in_flight", "partial", "cancelled"] or o.history[-1][1] == "cancelled"
    sim.check()


def test_a_limit_order_rests_behind_the_queue_and_fills_only_after_the_queue_ahead_is_consumed():
    sim = make_sim()
    mine = sim.submit(BID, 5, "limit", price=99)
    sim.run_until(0.1)
    assert mine.state == "working" and mine.queue_ahead_on_arrival == 40
    trades, _, _ = sim.book.add_market(ASK, 38, "bg", 0.2)                            # a seller consumes 38 of the 40 ahead of us
    sim._apply(trades)
    assert mine.filled == 0 and sim.book.queue_ahead(mine.id) == 2
    trades, _, _ = sim.book.add_market(ASK, 4, "bg", 0.3)                              # two more ahead, then two of ours: a partial fill
    sim._apply(trades)
    assert mine.filled == 2 and mine.state == "partial" and mine.fills[0].liquidity == "maker" and mine.fills[0].price == 99
    trades, _, _ = sim.book.add_market(ASK, 10, "bg", 0.4)
    sim._apply(trades)
    assert mine.state == "filled" and mine.filled == 5
    sim.check()


def test_latency_the_order_reaches_the_venue_after_the_delay_and_trades_against_the_book_as_it_is_then():
    sim = make_sim(Latency(submit=2.0))
    o = sim.submit(BID, 10, "market")
    sim.wake(1.0, lambda s: s.book.add_limit(ASK, 100, 4, "bg", 1.0))                  # a better offer appears while the order is in flight
    sim.run_until(1.99)
    assert o.state == "in_flight" and o.filled == 0
    sim.run_until(3.0)
    assert o.history[1] == (0.0, "in_flight") and o.history[2][0] == 2.0
    assert o.fills[0].price == 100 and o.fills[0].size == 4                              # it hit the offer that existed on arrival, not the one it saw at the decision
    assert (o.fills[1].price, o.fills[1].size) == (101, 6) and o.state == "filled"       # the rest comes from the 101 level it saw
    sim.check()


def test_the_strategy_sees_the_book_as_it_was_data_latency_ago():
    sim = make_sim(Latency(data=2.0))
    sim.wake(1.0, lambda s: s.book.add_limit(BID, 100, 5, "bg", 1.0))
    sim.run_until(1.5)
    sim.wake(1.5, lambda s: None)
    sim._snap()
    assert sim.view()["bid"] == 99                                                       # the new best bid is 0.5 old and not yet visible
    sim.run_until(3.5)
    assert sim.view()["bid"] == 100


def test_a_cancel_takes_effect_after_its_latency_and_the_order_can_fill_in_the_meantime():
    sim = make_sim(Latency(cancel=2.0))
    o = sim.submit(BID, 5, "limit", price=99)
    sim.run_until(0.5)
    sim.cancel(o)
    sim.wake(1.0, lambda s: s._apply(s.book.add_market(ASK, 45, "bg", 1.0)[0]))        # fully consumes the 40 ahead and our 5 before the cancel lands at 2.5
    sim.run_until(5.0)
    assert o.state == "filled" and o.filled == 5 and o.cancelled_size == 0
    sim2 = make_sim(Latency(cancel=2.0))
    o2 = sim2.submit(BID, 5, "limit", price=99)
    sim2.run_until(0.5)
    sim2.cancel(o2)
    sim2.run_until(5.0)
    assert o2.state == "cancelled" and o2.cancelled_size == 5 and o2.id not in sim2.book.orders and o2.history[-1][0] == pytest.approx(2.5)


def test_time_in_force_expires_a_resting_order_and_a_partly_filled_one_keeps_its_fills():
    sim = make_sim()
    o = sim.submit(BID, 5, "limit", price=99, expire_after=3.0)
    sim.wake(1.0, lambda s: s._apply(s.book.add_market(ASK, 42, "bg", 1.0)[0]))
    sim.run_until(10.0)
    assert o.state == "expired" and o.filled == 2 and o.cancelled_size == 3 and o.filled + o.cancelled_size == 5


def test_every_recorded_history_uses_only_legal_transitions_in_random_runs():
    for seed in range(15):
        sim = ExecutionSimulator(latency=Latency(data=0.3, submit=0.4, cancel=0.2, jitter=0.1), seed=seed)
        sim.run_until(20)
        os = [sim.submit(BID, 3, "market"), sim.submit(BID, 4, "limit", price=sim.book.best_bid, expire_after=5.0), sim.submit(ASK, 2, "limit", price=sim.book.best_ask + 1)]
        sim.wake(sim.t + 4.0, lambda s, o=os[2]: s.cancel(o))
        sim.run_until(60)
        sim.check()
        for o in os:
            for (_, a), (_, b) in zip(o.history, o.history[1:]):
                assert b == a or b in LEGAL[a]
            assert o.filled + o.cancelled_size + (sim.book.orders[o.id].size if o.id in sim.book.orders else 0) == o.size
            assert o.filled <= o.size


def test_an_illegal_transition_or_a_malformed_order_raises():
    sim = make_sim()
    o = sim.submit(BID, 1, "market")
    sim.run_until(1.0)
    with pytest.raises(BookError):
        sim._move(o, "working")
    for bad in (dict(side=0, size=1), dict(side=1, size=0), dict(side=1, size=1, kind="limit"), dict(side=1, size=True), dict(side=1, size=1, kind="stop")):
        with pytest.raises(BookError):
            sim.submit(**bad)
    with pytest.raises(ValueError):
        Latency(submit=-1)
    with pytest.raises(ValueError):
        Latency(data=float("nan"))


# ---------------------------------------------------------------------------------------------------------------------------- known answers by simulation
def test_fill_probability_of_a_passive_order_in_a_static_queue_is_the_poisson_tail():
    """Only market sells (rate mu), no cancels and no new limit orders: a buy order behind Q others and of size s fills by H iff at least Q + s sells arrive: P = P(Poisson(mu H) >= Q + s)."""
    mu, Q, H, n = 0.5, 4, 12.0, 600
    params = ZIParams(K=1, lam0=1e-12, theta=0.0, mu=mu, initial_depth=1, mid0=1000)
    hits = 0
    for r in range(n):
        sim = ExecutionSimulator(params, seed=r)
        sim.flow.mu_buy_off = True
        # rebuild: the best bid holds exactly Q background orders; no other flow except market sells
        for oid in list(sim.book.orders):
            sim.book.cancel(oid)
        sim.flow.bg.clear(); sim.flow.pos.clear()                                          # noqa: E702
        for _ in range(Q):
            sim.flow._add(BID, 990, 1, 0.0)                                                # noqa: SLF001
        for _ in range(1000):
            sim.flow._add(ASK, 1010, 1, 0.0)                                               # noqa: SLF001  (the market buys, at the same rate, hit asks far away: harmless)
        o = sim.submit(BID, 1, "limit", price=990)
        sim.run_until(H)
        hits += o.filled == 1
    from scipy.stats import poisson
    expected = 1.0 - poisson.cdf(Q, mu * H)                                                # at least Q + 1 sells
    p, lo, hi = wilson(hits, n, 3.0)
    assert lo <= expected <= hi, (expected, p, lo, hi)


def test_queue_estimators_pro_rata_is_unbiased_all_ahead_is_optimistic_and_all_behind_is_conservative():
    r = queue_estimator_study(n_rep=300, seed=2)["bias_estimate_minus_truth"]
    assert r["pro_rata"]["lower"] - 0.1 < 0.0 < r["pro_rata"]["upper"] + 0.1 and abs(r["pro_rata"]["mean"]) < 0.25
    assert r["all_ahead"]["upper"] < 0.0 and r["all_behind"]["lower"] > 0.0
    assert r["pro_rata"]["rmse"] < r["all_ahead"]["rmse"] < r["all_behind"]["rmse"]


def test_queue_tracker_arithmetic_by_hand():
    t = QueueTracker(10, 3, "all_ahead")
    t.on_cancel(4, 14)
    assert t.ahead == 6
    assert t.on_trade(8) == 2 and t.ahead == 0 and t.filled == 2                         # 6 ahead consumed, then 2 of ours
    p = QueueTracker(10, 2, "pro_rata")
    p.on_cancel(6, 20)                                                                   # level 20 including our 2: others 18, ahead share 10/18
    assert p.ahead == pytest.approx(10 - 6 * 10 / 18)
    b = QueueTracker(10, 1, "all_behind")
    b.on_cancel(100, 200)
    assert b.ahead == 10
    with pytest.raises(ValueError):
        QueueTracker(1, 1, "magic")


def test_the_passive_study_has_a_sensible_fill_probability_a_queue_and_no_adverse_selection_in_uninformed_flow():
    r = passive_fill_study(n_rep=300, horizon=20.0, seed=1)
    assert 0.4 < r["fill_probability"]["p"] < 0.95 and r["queue_ahead_on_arrival"]["mean"] > 3
    assert r["mid_after_minus_fill_price_ticks"]["lower"] > 0.3                              # the flow is uninformed: the fill earns about the half spread (a real flow would not)
    short = passive_fill_study(n_rep=300, horizon=2.0, seed=1)
    assert short["fill_probability"]["upper"] < r["fill_probability"]["lower"]               # a shorter horizon fills less often


def test_latency_raises_the_dispersion_of_the_cost_of_a_market_order_and_not_its_cost_of_crossing():
    sweep = latency_sweep([0.0, 20.0, 60.0], n_rep=150, seed=4)
    sd = [s["std_cost_vs_arrival"] for s in sweep]
    assert sd[0] < sd[1] < sd[2] and sd[2] > 2 * sd[0]
    means = [s["mean_cost_vs_arrival"] for s in sweep]
    assert all(abs(m["mean"] - means[0]["mean"]) < 4 * math.hypot(m["se"], means[0]["se"]) + 0.05 for m in means)         # the mid is a martingale: no systematic cost from the delay


def test_a_market_order_costs_about_half_the_spread_plus_what_it_walks():
    r = market_order_study(n_rep=200, size=1, seed=3)
    assert 0.45 < r["cost_vs_arrival_mid_ticks"]["mean"] < 0.6 and r["share_not_fully_filled"] == 0.0


# ---------------------------------------------------------------------------------------------------------------------------- point in time
def test_nothing_after_a_time_changes_what_the_simulation_and_the_strategy_saw_up_to_it():
    """Rewrite the future: two runs with the same seed that differ only in what our strategy does AFTER t = 30 have the same book, the same view and the same trade tape at t = 30."""
    def run(after):
        sim = ExecutionSimulator(latency=Latency(data=0.5, submit=0.3), seed=21)
        seen = {}

        def look(s):
            seen["view"] = s.view()
            seen["book"] = (s.book.best_bid, s.book.best_ask, tuple(s.book.depth(BID, 4)), tuple(s.book.depth(ASK, 4)))
            seen["tape"] = [(t.t, t.price, t.size) for t in s.trades]
            seen["events"] = s.n_events
        sim.wake(30.0, look)
        sim.wake(31.0, lambda s: after(s))
        sim.run_until(60.0)
        return seen, sim
    a, sa = run(lambda s: s.submit(BID, 7, "market"))
    b, sb = run(lambda s: s.submit(ASK, 3, "limit", price=s.book.best_ask - 1))
    c, sc = run(lambda s: None)
    assert a == b == c
    assert sa.orders and sb.orders and not sc.orders                                          # the futures differ (our orders), the past does not


# ---------------------------------------------------------------------------------------------------------------------------- clock and self-trade prevention
def test_the_clock_never_runs_backwards_and_events_due_now_are_still_processed():
    sim = make_sim(Latency())
    o = sim.submit(BID, 5, "market")                                                    # zero latency: it arrives at the current time
    sim.run_until(0.0)
    assert o.state == "filled" and sim.t == 0.0
    sim.run_until(10.0)
    sim.run_until(5.0)
    assert sim.t == 10.0
    with pytest.raises(BookError):
        sim.run_until(float("nan"))


def own_book(mode):
    sim = ExecutionSimulator(ZIParams(), Latency(), flow=False, self_trade=mode)
    sim.book.add_limit(ASK, 105, 10, "bg", 0.0)
    return sim


def test_self_trade_prevention_cancels_the_resting_or_the_incoming_own_order_and_the_default_allows_it():
    # default: our own sell rests at 101 and our own buy hits it: a self-trade (a wash, both fills are ours)
    sim = own_book("allow")
    sell = sim.submit(ASK, 4, "limit", price=101)
    sim.run_until(1.0)
    buy = sim.submit(BID, 4, "market")
    sim.run_until(2.0)
    assert sell.state == "filled" and buy.state == "filled" and sell.fills[0].liquidity == "maker" and buy.fills[0].price == 101
    # cancel_resting: the resting own sell is cancelled, the buy goes on to the next liquidity
    sim = own_book("cancel_resting")
    sell = sim.submit(ASK, 4, "limit", price=101)
    sim.run_until(1.0)
    buy = sim.submit(BID, 4, "market")
    sim.run_until(2.0)
    assert sell.state == "cancelled" and sell.filled == 0 and sell.cancelled_size == 4 and "self-trade" in sell.reason
    assert buy.state == "filled" and buy.fills[0].price == 105
    sim.check()
    # cancel_taker: the incoming own order is cancelled and the resting one stays
    sim = own_book("cancel_taker")
    sell = sim.submit(ASK, 4, "limit", price=101)
    sim.run_until(1.0)
    buy = sim.submit(BID, 4, "market")
    sim.run_until(2.0)
    assert buy.state == "cancelled" and buy.filled == 0 and buy.cancelled_size == 4 and sell.state == "working" and sim.book.level_size(ASK, 101) == 4
    lim = sim.submit(BID, 6, "limit", price=102)                                         # a marketable limit: nothing rests crossing the book
    sim.run_until(3.0)
    assert lim.state == "cancelled" and lim.id not in sim.book.orders
    sim.check()
    with pytest.raises(ValueError):
        ExecutionSimulator(self_trade="sometimes")
