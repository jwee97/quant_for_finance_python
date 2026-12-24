"""Monte-Carlo studies on the simulated order book (``book.py``): passive-order fill probability and queue position, the cost of a market order under latency, queue-position estimators against the exact
queue, and the Almgren-Chriss / Obizhaeva-Wang / Kyle checks. EVERYTHING HERE IS SIMULATED: the flow is a zero-intelligence model with the stated rates, nothing is calibrated to a market, and every number
carries a Wilson or normal interval and the seed.

Each study function takes only bounded numbers (the API checks the caps before calling) and is deterministic given ``seed``.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT, MAX_REPLICATIONS

import math

import numpy as np

from ..validation.sequential_sim import wilson
from .book import ASK, BID, ExecutionSimulator, Latency, QueueTracker, ZIParams, QUEUE_MODELS


def _mean_ci(x) -> dict:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return {"mean": float(a.mean()) if len(a) else float("nan"), "se": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": int(len(a))}
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    m = float(a.mean())
    return {"mean": m, "se": se, "lower": m - 1.96 * se, "upper": m + 1.96 * se, "n": int(len(a))}


@checked_counts(positive=('n_rep',), whole=('n_rep',))
@checked_counts(positive=('n_rep',), whole=('n_rep',), maximum={'n_rep': MAX_REPLICATIONS})
@checked_counts(finite=('horizon',), maximum={'horizon': MAX_COUNT})
def passive_fill_study(n_rep: int = 200, horizon: float = 20.0, size: int = 1, latency: Latency = Latency(), params: ZIParams = ZIParams(), warmup: float = 50.0, seed: int = 0, delta: float = 5.0) -> dict:
    """A buy limit order of ``size`` at the best bid as the strategy SEES it (the touch ``latency.data`` ago), cancelled after ``horizon``. Reports the share of runs in which it fills at all and in full, the
    time to the first fill, the queue ahead on arrival, and the adverse selection of the fills: the mid ``delta`` after the first fill minus the fill price, in ticks (a buyer filled at the bid is happy if this is above 0 and suffers adverse selection if it is below the half spread the order hoped to earn)."""
    filled_any = filled_full = 0
    t_first, ahead, adverse, spread_paid, fill_frac = [], [], [], [], []
    for r in range(n_rep):
        sim = ExecutionSimulator(params, latency, seed=seed * 1_000_003 + r)
        sim.run_until(warmup)
        v = sim.view()
        price = v["bid"]
        o = sim.submit(BID, size, "limit", price=price)
        sim.wake(sim.t + horizon, lambda s, o=o: s.cancel(o))
        after = {}

        def obs(s, kind, trades, o=o, after=after):
            if o.fills and "t" not in after:
                after["t"] = o.fills[0].t
            if "t" in after and "mid" not in after and s.t >= after["t"] + delta:
                after["mid"] = s.book.mid()
        sim.observer = obs
        sim.run_until(warmup + horizon + latency.submit + latency.cancel + latency.jitter * 10 + delta + 1.0)
        sim.check()
        ahead.append(o.queue_ahead_on_arrival if o.queue_ahead_on_arrival is not None else float("nan"))
        fill_frac.append(o.filled / size)
        if o.filled > 0:
            filled_any += 1
            t_first.append(o.fills[0].t - o.t_decision)
            f0 = o.fills[0]
            adverse.append(after.get("mid", float("nan")) - f0.price)
        filled_full += o.filled == size
    p_any, lo_any, hi_any = wilson(filled_any, n_rep)
    p_full, lo_full, hi_full = wilson(filled_full, n_rep)
    return {"n_rep": n_rep, "fill_probability": {"p": p_any, "lower": lo_any, "upper": hi_any}, "full_fill_probability": {"p": p_full, "lower": lo_full, "upper": hi_full},
            "time_to_first_fill": _mean_ci(t_first), "queue_ahead_on_arrival": _mean_ci(ahead), "filled_share": _mean_ci(fill_frac), "mid_after_minus_fill_price_ticks": _mean_ci(adverse),
            "label": "SIMULATED: zero-intelligence flow; no reaction to our order; not calibrated to a market", "seed": seed}


@checked_counts(positive=('n_rep',), whole=('n_rep',))
@checked_counts(positive=('n_rep',), whole=('n_rep',), maximum={'n_rep': MAX_REPLICATIONS})
def market_order_study(n_rep: int = 200, size: int = 5, side: int = BID, latency: Latency = Latency(), params: ZIParams = ZIParams(), warmup: float = 50.0, seed: int = 0) -> dict:
    """A market order decided at one instant: its cost against the TRUE mid at the decision (the arrival price) and against the mid the strategy saw (delayed by the data latency), with the split of the cost
    into the part before the order arrives (the market moved while the order was in flight) and the part paid at the book (spread and walking the levels). Costs are in ticks per share, positive = worse."""
    total, stale, pre, paid, unfilled = [], [], [], [], []
    for r in range(n_rep):
        sim = ExecutionSimulator(params, latency, seed=seed * 1_000_003 + r)
        sim.run_until(warmup)
        o = sim.submit(side, size, "market")
        mid_decision = sim.book.mid()
        sim.run_until(warmup + latency.submit + latency.jitter * 10 + 1.0)
        sim.check()
        if o.filled == 0:
            unfilled.append(1.0)
            continue
        unfilled.append(float(o.filled < size))
        mid_arrival = o.fills[0].mid_before
        total.append(side * (o.avg_price - mid_decision))
        stale.append(side * (o.avg_price - o.seen_mid))
        pre.append(side * (mid_arrival - mid_decision))
        paid.append(side * (o.avg_price - mid_arrival))
    return {"n_rep": n_rep, "cost_vs_arrival_mid_ticks": _mean_ci(total), "cost_vs_seen_mid_ticks": _mean_ci(stale), "market_move_before_arrival_ticks": _mean_ci(pre), "paid_at_the_book_ticks": _mean_ci(paid),
            "share_not_fully_filled": float(np.mean(unfilled)) if unfilled else float("nan"), "std_cost_vs_arrival": float(np.std(total, ddof=1)) if len(total) > 1 else float("nan"),
            "label": "SIMULATED: zero-intelligence flow; mechanical cost only (no information or permanent impact)", "seed": seed}


@checked_counts(positive=('n_rep',), whole=('n_rep',), maximum={'n_rep': MAX_REPLICATIONS})
def latency_sweep(latencies, n_rep: int = 150, size: int = 5, seed: int = 0, params: ZIParams = ZIParams()) -> list[dict]:
    """:func:`market_order_study` for a list of order latencies (data = submit = the value): the standard deviation of the cost grows with latency while its mean stays at the cost of crossing."""
    out = []
    for L in latencies:
        r = market_order_study(n_rep, size, BID, Latency(data=L, submit=L), params, seed=seed)
        out.append({"latency": L, "mean_cost_vs_arrival": r["cost_vs_arrival_mid_ticks"], "std_cost_vs_arrival": r["std_cost_vs_arrival"], "market_move_before_arrival": r["market_move_before_arrival_ticks"],
                    "paid_at_the_book": r["paid_at_the_book_ticks"]})
    return out


@checked_counts(positive=('n_rep',), whole=('n_rep',))
@checked_counts(positive=('n_rep',), whole=('n_rep',), maximum={'n_rep': MAX_REPLICATIONS})
@checked_counts(finite=('horizon',), maximum={'horizon': MAX_COUNT})
def queue_estimator_study(n_rep: int = 200, horizon: float = 8.0, params: ZIParams = ZIParams(), warmup: float = 50.0, seed: int = 0) -> dict:
    """A buy order of size 1 joins the best bid; level-2 changes are fed to a :class:`QueueTracker` of each model and the estimated queue ahead is compared with the exact queue ahead at the end of the run
    (only runs in which the order has not yet filled and the level did not change price). Bias = estimate minus truth in units of size: ``all_ahead`` is biased low (optimistic), ``all_behind`` high
    (conservative), ``pro_rata`` is the expected-value estimate under uniform cancellation."""
    err = {m: [] for m in QUEUE_MODELS}
    used = 0
    for r in range(n_rep):
        sim = ExecutionSimulator(params, Latency(), seed=seed * 1_000_003 + r)
        sim.run_until(warmup)
        price = sim.book.best_bid
        o = sim.submit(BID, 1, "limit", price=price)
        sim.run_until(sim.t + 1e-9)
        if o.state != "working":
            continue
        trackers = {m: QueueTracker(o.queue_ahead_on_arrival, 1, m) for m in QUEUE_MODELS}

        def obs(s, kind, trades, price=price, o=o, trackers=trackers):
            if kind == "cancel" and s.flow.last_cancel and s.flow.last_cancel[0] == BID and s.flow.last_cancel[1] == price:
                size_cancel = s.flow.last_cancel[2]
                before = s.book.level_size(BID, price) + size_cancel
                for t in trackers.values():
                    t.on_cancel(size_cancel, before)
            vol = sum(t.size for t in trades if t.price == price and t.taker_side == ASK and t.maker_owner == "bg")
            if vol:
                for t in trackers.values():
                    t.on_trade(vol)
        sim.observer = obs
        sim.run_until(sim.t + horizon)
        if o.state != "working" or o.id not in sim.book.orders:
            continue
        truth = sim.book.queue_ahead(o.id)
        used += 1
        for m, t in trackers.items():
            err[m].append(t.ahead - truth)
    res = {m: {**_mean_ci(e), "rmse": float(np.sqrt(np.mean(np.square(e)))) if e else float("nan")} for m, e in err.items()}
    return {"n_used": used, "n_rep": n_rep, "bias_estimate_minus_truth": res, "label": "SIMULATED: the truth is the exact queue of the simulated book; real level-2 data has no such truth", "seed": seed}


@checked_counts(positive=('n_rep',), whole=('n_rep',))
@checked_counts(positive=('n_rep',), whole=('n_rep',), maximum={'n_rep': MAX_REPLICATIONS})
@checked_counts(positive=('n_slices',), maximum={'n_slices': MAX_COUNT})
def parent_order_study(n_rep: int = 50, quantity: int = 60, n_slices: int = 6, interval: float = 5.0, side: int = BID, latency: Latency = Latency(), params: ZIParams = ZIParams(),
                       warmup: float = 50.0, seed: int = 0, fee_per_unit: float = 0.0) -> dict:
    """A parent order of ``quantity`` units executed as ``n_slices`` equal market child orders, one every ``interval`` (a TWAP), in the simulated book; its implementation shortfall against the true mid at the
    decision with the exact five-part split of ``attribution.implementation_shortfall`` (prices in ticks). Decision price = the true mid when the first child is decided; arrival price = the true mid when
    the first child reaches the venue; end price = the true mid ``interval`` after the last child. ``fee_per_unit`` is in ticks. The market-move term here includes the order's own mechanical impact."""
    from .attribution import ParentOrder, implementation_shortfall

    per = quantity // n_slices
    rows, detail = [], None
    for r in range(n_rep):
        sim = ExecutionSimulator(params, latency, seed=seed * 1_000_003 + r)
        sim.run_until(warmup)
        kids, mids = [], {}

        def send(s, kids=kids):
            kids.append(s.submit(side, per, "market"))
        t_dec = sim.t
        for k in range(n_slices):
            sim.wake(t_dec + k * interval, send)
        sim.wake(t_dec, lambda s, m=mids: m.setdefault("decision", s.book.mid()))
        sim.wake(t_dec + latency.submit, lambda s, m=mids: m.setdefault("arrival", s.book.mid()))
        t_end = t_dec + n_slices * interval
        sim.wake(t_end, lambda s, m=mids: m.setdefault("end", s.book.mid()))
        sim.run_until(t_end + latency.submit + latency.jitter * 10 + 1.0)
        sim.check()
        fills = [f for o in kids for f in o.fills]
        if not fills or not all(k in mids for k in ("decision", "arrival", "end")):
            continue
        order = ParentOrder(side, float(per * n_slices), mids["decision"], mids["arrival"], mids["end"], fee_per_unit * sum(f.size for f in fills))
        res = implementation_shortfall(order, [f.size for f in fills], [f.price for f in fills], [f.mid_before for f in fills])
        rows.append(res)
        if detail is None:
            detail = {"fills": [{"t": f.t, "price": f.price, "size": f.size, "mid_before": f.mid_before} for f in fills], "decision": mids["decision"], "arrival": mids["arrival"], "end": mids["end"],
                      "result": {k: res[k] for k in ("total", "parts", "gap", "fill_rate")}}
    keys = ["delay", "market_move", "execution", "opportunity", "fees"]
    parts = {k: _mean_ci([r["parts"][k] for r in rows]) for k in keys}
    return {"n_rep": n_rep, "n_used": len(rows), "total_ticks": _mean_ci([r["total"] for r in rows]), "parts_ticks": parts, "max_identity_gap": float(max([abs(r["gap"]) for r in rows] or [0.0])),
            "fill_rate": _mean_ci([r["fill_rate"] for r in rows]), "example": detail, "label": "SIMULATED: ticks of the simulated book; the market-move term includes the order's own mechanical impact (no counterfactual path)", "seed": seed}
