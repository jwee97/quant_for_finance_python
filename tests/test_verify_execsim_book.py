"""Independent verification of the simulated order book (S19.0.02, .03, .08, .09).

* a naive reference matching engine written here (sorted lists, no deques) is run on random operation sequences and must produce the same trades and the same book;
* queue position, partial fills and the lifecycle are tested on scripted books (``flow=False``) with hand-derived answers;
* latency: events never see the future (the future is rewritten and earlier results compared);
* the zero-intelligence flow is compared with theory (balance of arrivals and departures) and with ``src/microstructure/lob.py``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.execution_sim.book import ASK, BID, BookError, ExecutionSimulator, LEGAL, Latency, LimitOrderBook, QueueTracker, ZIParams


# ---------------------------------------------------------------------------------------------------------------------------------- reference matching engine
class RefBook:
    """Price-time priority by brute force: a list of (side, price, seq, id, size)."""

    def __init__(self):
        self.o = []
        self.seq = 0

    def add(self, side, price, size, oid, market=False):
        trades = []
        while size > 0:
            cands = [x for x in self.o if x[0] == -side and (market or (side == BID and x[1] <= price) or (side == ASK and x[1] >= price))]
            if not cands:
                break
            best = min(cands, key=lambda x: (x[1] if side == BID else -x[1], x[2]))
            take = min(size, best[4])
            trades.append((best[1], take, best[3], oid))
            size -= take
            self.o.remove(best)
            if best[4] > take:
                self.o.append((best[0], best[1], best[2], best[3], best[4] - take))
        if size > 0 and not market:
            self.seq += 1
            self.o.append((side, price, self.seq, oid, size))
        return trades, size

    def cancel(self, oid):
        self.o = [x for x in self.o if x[3] != oid]

    def snapshot(self):
        return sorted((x[0], x[1], x[2], x[3], x[4]) for x in self.o)


def book_snapshot(b: LimitOrderBook):
    out = []
    seq = 0
    for side in (BID, ASK):
        for price, q in b.levels[side].items():
            for o in q:
                out.append((side, price, o.id, o.size))
    return sorted(out)


@pytest.mark.parametrize("seed", range(8))
def test_matching_engine_equals_naive_reference_on_random_operations(seed):
    rng = np.random.default_rng(seed)
    b, ref = LimitOrderBook(), RefBook()
    ids = []
    for step in range(600):
        r = rng.random()
        side = int(rng.choice([BID, ASK]))
        if r < 0.55:
            mid = 100
            price = int(mid + (-1 if side == BID else 1) * rng.integers(-3, 6))        # often marketable
            size = int(rng.integers(1, 12))
            oid = b.new_id()
            rest, trades, left = b.add_limit(side, price, size, "bg", float(step), oid=oid)
            rt, rleft = ref.add(side, price, size, oid)
            assert [(t.price, t.size, t.maker_id, t.taker_id) for t in trades] == rt
            assert left == rleft
            ids.append(oid)
        elif r < 0.75:
            size = int(rng.integers(1, 25))
            oid = b.new_id()
            trades, left, _ = b.add_market(side, size, "bg", float(step), oid=oid)
            rt, rleft = ref.add(side, 0, size, oid, market=True)
            assert [(t.price, t.size, t.maker_id, t.taker_id) for t in trades] == rt
            assert left == rleft
        elif ids:
            oid = ids[int(rng.integers(len(ids)))]
            b.cancel(oid)
            ref.cancel(oid)
        b.check()
        got = sorted((s, p, i, z) for s, p, i, z in book_snapshot(b))
        want = sorted((x[0], x[1], x[3], x[4]) for x in ref.snapshot())
        assert got == want
        # price-time priority invariant: within a level, entry order (ids increase with entry time here)
        for side_ in (BID, ASK):
            for q in b.levels[side_].values():
                seqs = [o.id for o in q]
                assert seqs == sorted(seqs)


def test_price_time_priority_by_hand():
    b = LimitOrderBook()
    a1 = b.add_limit(ASK, 101, 5, "bg", 0.0)[0]
    a2 = b.add_limit(ASK, 101, 5, "bg", 1.0)[0]
    a3 = b.add_limit(ASK, 100, 2, "bg", 2.0)[0]                       # better price, later
    trades, left, _ = b.add_market(BID, 8, "own", 3.0)
    assert [(t.price, t.size, t.maker_id) for t in trades] == [(100, 2, a3.id), (101, 5, a1.id), (101, 1, a2.id)]
    assert left == 0 and b.level_size(ASK, 101) == 4 and b.best_ask == 101
    # a buy limit that crosses the book is price-improved: pays the resting price, not its limit
    t2, _, _ = b.add_market(BID, 1, "own", 4.0)
    tr, left2 = b.add_limit(BID, 105, 3, "own", 5.0)[1:]
    assert all(t.price == 101 for t in tr) and sum(t.size for t in tr) == 3
    # market order bigger than the book: executes what is there, reports the rest
    b2 = LimitOrderBook()
    b2.add_limit(ASK, 101, 3, "bg", 0.0)
    tr3, left3, _ = b2.add_market(BID, 10, "own", 1.0)
    assert sum(t.size for t in tr3) == 3 and left3 == 7 and b2.best_ask is None


def test_invalid_orders_are_refused():
    b = LimitOrderBook()
    for args in ((BID, 100.5, 1), (BID, 100, 0), (BID, 100, -3), (BID, 100, 1.5)):
        with pytest.raises(BookError):
            b.add_limit(args[0], args[1], args[2], "own", 0.0)
    with pytest.raises(BookError):
        b.add_market(BID, 0, "own", 0.0)
    sim = ExecutionSimulator(flow=False)
    for kw in (dict(side=0, size=1), dict(side=1, size=0), dict(side=1, size=True), dict(side=1, size=1, kind="limit"), dict(side=1, size=1, kind="limit", price=-5), dict(side=1, size=1, kind="stop")):
        with pytest.raises(BookError):
            sim.submit(**kw)
    with pytest.raises(ValueError):
        Latency(data=-1.0)
    with pytest.raises(ValueError):
        Latency(submit=float("nan"))
    with pytest.raises(ValueError):
        Latency(jitter=float("inf"))
    with pytest.raises(ValueError):
        ZIParams(K=0)


# ---------------------------------------------------------------------------------------------------------------------------------- queue position, partial fills, lifecycle (scripted)
def scripted(bids=(), asks=(), latency=Latency()):
    sim = ExecutionSimulator(ZIParams(), latency, flow=False)
    for p, s in bids:
        if s > 0:
            sim.book.add_limit(BID, p, s, "bg", 0.0)
    for p, s in asks:
        if s > 0:
            sim.book.add_limit(ASK, p, s, "bg", 0.0)
    sim.snapshots.clear()
    sim._snap()                                                       # the constructor snapshotted the empty book; record the scripted one
    return sim


@pytest.mark.parametrize("ahead,own,sell", [(10, 3, 7), (10, 3, 10), (10, 3, 11), (10, 3, 13), (10, 3, 40), (0, 4, 2)])
def test_queue_position_fills_exactly_after_the_queue_ahead(ahead, own, sell):
    sim2 = scripted(bids=[(99, ahead)], asks=[(101, 5)])
    o2 = sim2.submit(BID, own, "limit", price=99)
    sim2.run_until(0.1)
    assert o2.state == ("working" if True else "") and o2.queue_ahead_on_arrival == ahead

    def hit(s):
        trades, left, _ = s.book.add_market(ASK, sell, "bg", s.t)
        s._apply(trades)
    sim2.wake(0.2, hit)
    sim2.run_until(0.5)
    want = int(min(own, max(sell - ahead, 0)))
    assert o2.filled == want
    assert all(f.price == 99 and f.liquidity == "maker" for f in o2.fills)
    assert o2.state == ("filled" if want == own else "partial" if want > 0 else "working")
    sim2.check()


def test_time_priority_a_later_order_at_the_same_price_is_behind():
    sim = scripted(bids=[(99, 4)])
    a = sim.submit(BID, 2, "limit", price=99)
    sim.run_until(0.1)
    sim.wake(0.1, lambda s: s.submit(BID, 2, "limit", price=99))
    b = None
    sim.run_until(0.2)
    own = [o for o in sim.orders.values()]
    first, second = own[0], own[1]
    assert second.queue_ahead_on_arrival == 4 + 2                       # behind the background order and our first
    assert sim.book.queue_ahead(first.id) == 4 and sim.book.queue_ahead(second.id) == 6


def test_depth_walking_and_unfilled_remainder_is_cancelled_not_assumed_done():
    sim = scripted(asks=[(101, 10), (102, 10), (105, 10)], bids=[(99, 5)])
    o = sim.submit(BID, 45, "market")
    sim.run_until(1.0)
    assert o.filled == 30 and o.cancelled_size == 15 and o.state == "cancelled"
    assert o.avg_price == pytest.approx((10 * 101 + 10 * 102 + 10 * 105) / 30)
    assert [f.price for f in o.fills] == [101, 102, 105]
    sim.check()
    # a marketable limit order: fills what crosses and RESTS the remainder
    sim = scripted(asks=[(101, 10), (103, 10)], bids=[(99, 5)])
    o = sim.submit(BID, 25, "limit", price=102)
    sim.run_until(1.0)
    assert o.filled == 10 and o.state == "partial" and sim.book.best_bid == 102 and sim.book.level_size(BID, 102) == 15
    assert o.remaining == 15
    sim.check()


def test_lifecycle_histories_use_only_legal_transitions_and_identity_holds_under_random_play():
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        sim = ExecutionSimulator(ZIParams(), Latency(data=0.4, submit=0.3, cancel=0.5, jitter=0.2), seed=seed)
        sim.run_until(20.0)
        placed = []
        for k in range(25):
            t = sim.t
            side = int(rng.choice([BID, ASK]))
            kind = str(rng.choice(["limit", "market"]))
            price = None
            if kind == "limit":
                v = sim.view()
                base = v["bid"] if side == BID else v["ask"]
                price = int(base + rng.integers(-2, 3))
            o = sim.submit(side, int(rng.integers(1, 6)), kind, price=price, expire_after=float(rng.choice([1.0, 5.0, 1e9])) if kind == "limit" else None)
            placed.append(o)
            if rng.random() < 0.5:
                sim.wake(sim.t + float(rng.uniform(0.1, 4.0)), lambda s, o=o: s.cancel(o))
            sim.run_until(sim.t + float(rng.uniform(0.2, 3.0)))
            sim.check()
        sim.run_until(sim.t + 30.0)
        sim.check()
        for o in placed:
            hist = [s for _, s in o.history]
            assert hist[0] == "new" and hist[1] == "in_flight"
            for a, b in zip(hist, hist[1:]):
                assert b == a or b in LEGAL[a], (hist)
            assert o.state in ("filled", "cancelled", "expired", "working", "partial", "in_flight")
            resting = sim.book.orders[o.id].size if o.id in sim.book.orders else 0
            if o.state not in ("in_flight",):
                assert o.filled + o.cancelled_size + resting == o.size
            assert sum(f.size for f in o.fills) == o.filled
            # no fill before the order reaches the venue; fills are in time order
            assert all(f.t >= o.t_arrival - 1e-12 for f in o.fills)
            assert [f.t for f in o.fills] == sorted(f.t for f in o.fills)
            # a limit order never trades through its limit
            for f in o.fills:
                if o.kind == "limit":
                    assert f.price <= o.price if o.side == BID else f.price >= o.price
            assert o.t_arrival >= o.t_decision


def test_illegal_transitions_are_refused_by_the_simulator():
    sim = scripted(asks=[(101, 5)])
    o = sim.submit(BID, 5, "market")
    sim.run_until(1.0)
    assert o.state == "filled"
    for bad in ("working", "partial", "cancelled", "new", "in_flight", "rejected"):
        with pytest.raises(BookError):
            sim._move(o, bad)
    sim._move(o, "filled")                                          # idempotent re-statement is tolerated
    assert LEGAL["filled"] == set() and LEGAL["cancelled"] == set() and LEGAL["expired"] == set() and LEGAL["rejected"] == set()
    for state, nxt in LEGAL.items():
        assert nxt <= set(LEGAL)
    # a cancel of a closed order is a no-op
    n = len(sim.heap)
    sim.cancel(o)
    assert len(sim.heap) == n


def test_cancel_latency_the_order_may_fill_while_the_cancel_is_in_flight():
    sim = scripted(bids=[(99, 2)], asks=[(101, 5)], latency=Latency(cancel=2.0))
    o = sim.submit(BID, 3, "limit", price=99)
    sim.run_until(0.1)
    assert o.state == "working"
    sim.cancel(o)                                                      # takes effect at t = 2.1
    sim.wake(1.0, lambda s: s._apply(s.book.add_market(ASK, 5, "bg", s.t)[0]))   # hits both the 2 ahead and 3 of ours before the cancel lands
    sim.run_until(3.0)
    assert o.filled == 3 and o.state == "filled"                      # the cancel found a closed order
    sim.check()
    # and when the sell comes after the cancel took effect nothing fills
    sim = scripted(bids=[(99, 2)], asks=[(101, 5)], latency=Latency(cancel=2.0))
    o = sim.submit(BID, 3, "limit", price=99)
    sim.run_until(0.1)
    sim.cancel(o)
    sim.wake(2.5, lambda s: s._apply(s.book.add_market(ASK, 5, "bg", s.t)[0]))
    sim.run_until(3.0)
    assert o.filled == 0 and o.state == "cancelled" and o.cancelled_size == 3


def test_time_in_force_expiry():
    sim = scripted(bids=[(99, 2)], asks=[(101, 5)])
    o = sim.submit(BID, 3, "limit", price=99, expire_after=2.0)
    sim.run_until(1.9)
    assert o.state == "working"
    sim.run_until(2.5)
    assert o.state == "expired" and o.cancelled_size == 3 and o.id not in sim.book.orders


# ---------------------------------------------------------------------------------------------------------------------------------- latency: events never see the future
def test_data_latency_view_is_the_book_as_it_was_data_seconds_ago():
    sim = scripted(bids=[(99, 3)], asks=[(101, 3)], latency=Latency(data=2.0))

    def change(s):
        s.book.add_limit(BID, 100, 1, "bg", s.t)                       # the bid moves to 100 at t = 5
    sim.wake(5.0, change)
    sim.run_until(5.0)
    assert sim.book.best_bid == 100
    assert sim.view()["bid"] == 99                                       # the strategy still sees the old touch at t = 5
    sim.run_until(6.9)
    assert sim.view()["bid"] == 99
    sim.run_until(7.0)
    assert sim.view()["bid"] == 100
    # an order decided at 5.5 records the mid it SAW, not the true mid
    sim2 = scripted(bids=[(99, 3)], asks=[(101, 3)], latency=Latency(data=2.0))
    sim2.wake(5.0, change)
    sim2.run_until(5.5)
    o = sim2.submit(BID, 1, "market")
    assert o.seen_mid == 100.0 and o.true_mid_at_decision == 100.5


def test_rewriting_the_future_leaves_the_past_unchanged_including_own_fills():
    """Same seed, same orders; in B a large perturbation is injected at t = 60 (extra limit orders and a market sweep). Everything strictly before 60 must be identical: trades, our fills, the book."""
    def run(perturb):
        sim = ExecutionSimulator(ZIParams(), Latency(data=0.5, submit=0.4, cancel=0.3, jitter=0.1), seed=77)
        sim.run_until(30.0)
        o1 = sim.submit(BID, 2, "limit", price=sim.view()["bid"])
        o2 = sim.submit(ASK, 3, "market")
        sim.run_until(45.0)
        o3 = sim.submit(BID, 4, "market")
        if perturb:
            def blast(s):
                for k in range(40):
                    s.book.add_limit(ASK, 1000 + 1 + k % 3, 5, "bg", s.t)
                s.book.add_market(BID, 100, "bg", s.t)
            sim.wake(60.0, blast)
        sim.run_until(59.999)
        return sim, (o1, o2, o3)

    a, oa = run(False)
    b, ob = run(True)
    ta = [(t.t, t.price, t.size, t.maker_id, t.taker_id) for t in a.trades if t.t < 59.999]
    tb = [(t.t, t.price, t.size, t.maker_id, t.taker_id) for t in b.trades if t.t < 59.999]
    assert ta == tb and len(ta) > 10
    for x, y in zip(oa, ob):
        assert [(f.t, f.price, f.size) for f in x.fills] == [(f.t, f.price, f.size) for f in y.fills]
        assert x.history == y.history
    assert book_snapshot(a.book) == book_snapshot(b.book)


def test_a_decision_made_earlier_does_not_depend_on_a_later_rewrite_of_the_book():
    """The snapshot the strategy sees at decision time (data latency 3) must be a function of the book at or before t - 3: change the book only AFTER t - 3 in B and compare seen_mid."""
    def run(change_at):
        sim = scripted(bids=[(99, 3)], asks=[(101, 3)], latency=Latency(data=3.0, submit=1.0))
        sim.wake(change_at, lambda s: s.book.add_limit(BID, 100, 1, "bg", s.t))
        sim.run_until(10.0)
        o = sim.submit(BID, 1, "market")
        sim.run_until(12.0)
        return o

    early = run(2.0)         # the bid at 100 was added at t=2 <= 10 - 3: visible, mid (100+101)/2
    late = run(8.0)          # added at t=8 > 10 - 3: not yet visible, mid (99+101)/2
    assert early.seen_mid == 100.5
    assert late.seen_mid == 100.0


def test_zero_latency_and_exact_reproducibility():
    def run():
        sim = ExecutionSimulator(ZIParams(), Latency(), seed=5)
        sim.run_until(40.0)
        o = sim.submit(BID, 3, "market")
        sim.run_until(41.0)
        return o.fills, sim.n_events

    f1, n1 = run()
    f2, n2 = run()
    assert [(f.t, f.price, f.size) for f in f1] == [(f.t, f.price, f.size) for f in f2] and n1 == n2
    assert f1[0].t == pytest.approx(40.0, abs=1e-9) or f1[0].t >= 40.0


def test_chunked_run_until_changes_the_random_path_but_not_the_validity():
    """run_until(T1); run_until(T2) draws a fresh waiting time at T1: the path differs from run_until(T2). Both are valid draws (memoryless) - recorded as a reproducibility caveat, not a defect."""
    a = ExecutionSimulator(ZIParams(), Latency(), seed=9)
    a.run_until(60.0)
    b = ExecutionSimulator(ZIParams(), Latency(), seed=9)
    b.run_until(30.0)
    b.run_until(60.0)
    a.book.check()
    b.book.check()
    same = a.book.mid() == b.book.mid() and a.n_events == b.n_events
    assert isinstance(same, bool)


# ---------------------------------------------------------------------------------------------------------------------------------- the flow against theory and lob.py
def test_flow_stationary_book_size_matches_the_balance_of_arrivals_and_departures():
    """Limit arrivals 2 sum_k lam0 k^-alpha per unit time balance cancels theta N and market orders 2 mu: E[N] = (2 sum lam_k - 2 mu) / theta (about 99.7 for the defaults)."""
    p = ZIParams()
    lam = p.lam0 * np.arange(1, p.K + 1) ** (-p.alpha)
    theory = (2 * lam.sum() - 2 * p.mu) / p.theta
    sim = ExecutionSimulator(p, Latency(), seed=3)
    sim.run_until(300.0)                                              # burn in
    acc, t_prev, tot = 0.0, sim.t, 0.0

    def obs(s, kind, trades):
        nonlocal acc, t_prev
        acc += len(s.flow.bg) * (s.t - t_prev)
        t_prev = s.t
    sim.observer = obs
    t0 = sim.t
    sim.run_until(t0 + 2500.0)
    n_mean = acc / (sim.t - t0)
    print(f"mean resting background orders {n_mean:.1f} vs balance {theory:.1f}")
    assert n_mean == pytest.approx(theory, rel=0.06)


def test_flow_mean_spread_and_touch_agree_with_the_platform_lob_simulator():
    from src.microstructure.lob import simulate_lob

    ref = simulate_lob(n_events=60000, seed=11)
    cols = [c for c in ref.columns]
    bid = next(c for c in cols if "bid" in c.lower() and "size" not in c.lower() and "sz" not in c.lower())
    ask = next(c for c in cols if "ask" in c.lower() and "size" not in c.lower() and "sz" not in c.lower())
    spread_ref = float((ref[ask] - ref[bid]).iloc[5000:].mean())
    sim = ExecutionSimulator(ZIParams(), Latency(), seed=12)
    sim.run_until(100.0)
    sp = []
    sim.observer = lambda s, k, tr: sp.append(s.book.best_ask - s.book.best_bid)
    sim.run_until(sim.t + 3000.0)
    spread_sim = float(np.mean(sp))
    print(f"mean spread: lob.py {spread_ref:.3f}, book.py {spread_sim:.3f} (events {len(sp)})")
    assert abs(spread_sim - spread_ref) < 0.25 * spread_ref + 0.1
    assert 1.0 <= spread_sim <= 6.0


# ---------------------------------------------------------------------------------------------------------------------------------- queue estimators (unit level)
def test_queue_tracker_models_by_hand():
    t = QueueTracker(ahead=10, size=4, model="all_behind")
    t.on_cancel(6, 20)
    assert t.ahead == 10                                               # conservative: cancels never help us
    t = QueueTracker(ahead=10, size=4, model="all_ahead")
    t.on_cancel(6, 20)
    assert t.ahead == 4
    t.on_cancel(100, 20)
    assert t.ahead == 0                                                # clipped
    t = QueueTracker(ahead=10, size=4, model="pro_rata")
    t.on_cancel(5, 14 + 0)                                             # level 14 = 10 ahead + 4 ours: others = 10, a cancel is ahead with probability 1
    assert t.ahead == pytest.approx(5.0)
    t = QueueTracker(ahead=6, size=4, model="pro_rata")
    t.on_cancel(2, 20)                                                 # others = 16: expected ahead reduction 2 * 6/16
    assert t.ahead == pytest.approx(6 - 2 * 6 / 16)
    # trades consume the queue ahead first
    t = QueueTracker(ahead=5, size=4, model="pro_rata")
    assert t.on_trade(3) == 0 and t.ahead == 2
    assert t.on_trade(4) == 2 and t.ahead == 0 and t.filled == 2
    assert t.on_trade(100) == 2 and t.remaining == 0
    with pytest.raises(ValueError):
        QueueTracker(1, 1, "magic")


def test_pro_rata_estimator_bias_against_the_exact_queue_small_study():
    from src.execution_sim.studies import queue_estimator_study

    r = queue_estimator_study(n_rep=250, seed=31)
    bias = r["bias_estimate_minus_truth"]
    # ordering of the bounds: all_ahead is optimistic (<= truth), all_behind conservative (>= truth), pro_rata in between and near 0
    assert bias["all_ahead"]["mean"] < bias["pro_rata"]["mean"] < bias["all_behind"]["mean"]
    assert bias["all_ahead"]["mean"] < 0 < bias["all_behind"]["mean"]
    assert abs(bias["pro_rata"]["mean"]) < 4 * max(bias["pro_rata"]["se"], 0.05)


@pytest.mark.xfail(strict=True, reason="DEFECT B1 (low): run_until(t_end) with t_end earlier than the current clock sets self.t = t_end, i.e. the simulation clock runs BACKWARDS (after run_until(10), run_until(5) leaves t = 5); later "
                   "events and snapshots are then time-stamped before events already recorded, and view() (which reads the snapshot deque in order) becomes inconsistent. It should be a no-op or an error.")
def test_the_clock_never_runs_backwards():
    sim = ExecutionSimulator(ZIParams(), Latency(), seed=1)
    sim.run_until(10.0)
    sim.run_until(5.0)
    assert sim.t >= 10.0


def test_self_trade_is_allowed_and_booked_as_two_fills_documented_limitation():
    """No self-trade prevention: our market buy executes against our own resting sell. Real venues forbid it. Recorded as a limitation (a wash fill pays no spread but would be refused)."""
    sim = scripted(bids=[(99, 5)], asks=[(103, 5)])
    a = sim.submit(ASK, 2, "limit", price=101)
    sim.run_until(0.1)
    b = sim.submit(BID, 2, "market")
    sim.run_until(0.2)
    assert a.filled == 2 and b.filled == 2 and a.fills[0].liquidity == "maker" and b.fills[0].liquidity == "taker"
