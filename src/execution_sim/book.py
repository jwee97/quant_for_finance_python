"""An event-driven limit order book with price-time priority, our own orders, latency, partial fills and queue position (S19.0.01, .02, .03, .08, .09).

What is modelled, exactly
-------------------------
* A central limit order book on an integer price grid (ticks). Orders at a price rest in FIFO order (price-time priority). A marketable order executes against the opposite side level by level, oldest
  first; a limit order that is not marketable rests at the back of its queue. Sizes are integers (shares or contracts), so every fill is a whole number and the identity
  ``size resting + size executed + size cancelled = size entered`` holds for every order.
* **Other participants** are a zero-intelligence flow (:class:`ZIFlow`): the model of ``src/microstructure/lob.py`` (Smith, Farmer, Gillemot, Krishnamurthy 2003; Cont, Stoikov, Talreja 2010), with the
  same rates (a limit buy ``k`` ticks below the best ask at rate ``lam0 * k**-alpha`` for ``k = 1..K``, a limit sell ``k`` ticks above the best bid likewise, each resting order cancelled at rate ``theta``,
  market buys and sells at rate ``mu`` each) but with the ORDERS kept as individual objects, which the platform's aggregate simulator does not do and queue position needs. Events are drawn by the
  Gillespie algorithm, so inter-arrival times are exponential with the state-dependent total rate.
* **Our orders** (:class:`ExecutionSimulator`) pass through four delays: the market-data delay (the strategy sees the book as it was ``data`` seconds ago), the submission delay (the order reaches the
  venue ``submit`` seconds after the decision), the cancel delay (a cancel takes effect ``cancel`` seconds after it is sent; the order may fill in the meantime) and, optionally, a time-in-force expiry.
  The lifecycle is ``new -> in_flight -> working -> partial -> filled`` with the exits ``rejected``, ``cancelled`` and ``expired``; :data:`LEGAL` lists the allowed transitions and ``tests`` check that every
  recorded history uses only those.
* Our orders only consume or add displayed liquidity. **Nothing reacts to them** (the flow is exogenous): there is no permanent or information impact and no feedback, so a result from this simulator is the
  MECHANICAL cost of the order against this model of flow, a simulated assumption and not a calibrated one.

Queue position
--------------
``queue_ahead(order)`` is the exact size queued ahead of a resting order (the simulator knows every order). :class:`QueueTracker` is what a backtest on level-2 data can do instead: it sees only the level
size and the trades, so it must ASSUME where cancellations come from (``pro_rata``: in proportion to the part of the queue ahead; ``all_ahead``: every cancel is ahead of us, the optimistic bound; ``all_behind``:
none is, the conservative bound). ``tests/test_execution_sim_book.py`` and the API study compare each assumption with the exact answer.

References: Smith, Farmer, Gillemot, Krishnamurthy (2003) Quantitative Finance 3(6):481-514; Cont, Stoikov, Talreja (2010) Operations Research 58(3):549-563 (both as cited by ``src/microstructure/lob.py``;
not re-read for this module). The queue models are standard modelling choices, not a published algorithm that was reproduced.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import heapq
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# an order's lifecycle: state -> states it may move to
LEGAL = {"new": {"in_flight", "rejected"}, "in_flight": {"working", "partial", "filled", "rejected", "cancelled", "expired"},
         "working": {"partial", "filled", "cancelled", "expired"}, "partial": {"partial", "filled", "cancelled", "expired"},
         "filled": set(), "rejected": set(), "cancelled": set(), "expired": set()}
OPEN_STATES = ("new", "in_flight", "working", "partial")
BID, ASK = 1, -1


@dataclass
class Resting:
    id: int
    owner: str            # "bg" (the exogenous flow) or "own"
    side: int             # BID = +1, ASK = -1
    price: int
    size: int             # remaining
    t: float
    entered: int = 0


@dataclass(frozen=True)
class Trade:
    t: float
    price: int
    size: int
    taker_side: int       # +1 a buyer took, -1 a seller took
    maker_id: int
    taker_id: int
    maker_owner: str
    taker_owner: str
    bid_before: int | None
    ask_before: int | None


class BookError(ValueError):
    pass


class LimitOrderBook:
    """Price-time priority book. Prices are integer ticks; sizes integers."""

    def __init__(self):
        self.levels: dict[int, dict[int, deque]] = {BID: {}, ASK: {}}
        self.orders: dict[int, Resting] = {}
        self._next = 1
        self._best: dict[int, int | None] = {BID: None, ASK: None}
        self.on_remove = None                                         # called with an order id when an order leaves the book (executed in full or cancelled)
        self.self_trade = "allow"                                     # "allow" (an own order may trade against another own order, as in a book without prevention), "cancel_resting" or "cancel_taker"
        self.stp: list = []                                           # self-trade-prevention actions of the latest operation: ("resting" | "taker", order id, size cancelled)

    # -- views ------------------------------------------------------------------------------------------------------------------------------------
    @property
    def best_bid(self) -> int | None:
        return self._best[BID]

    @property
    def best_ask(self) -> int | None:
        return self._best[ASK]

    def mid(self) -> float:
        b, a = self._best[BID], self._best[ASK]
        return float("nan") if b is None or a is None else 0.5 * (b + a)

    def level_size(self, side: int, price: int) -> int:
        q = self.levels[side].get(price)
        return sum(o.size for o in q) if q else 0

    def depth(self, side: int, n: int = 5) -> list[tuple[int, int]]:
        prices = sorted(self.levels[side], reverse=(side == BID))[:n]
        return [(p, self.level_size(side, p)) for p in prices]

    def queue_ahead(self, order_id: int) -> int:
        """The size queued ahead of a resting order (exact)."""
        o = self.orders.get(order_id)
        if o is None:
            raise BookError(f"order {order_id} is not resting")
        ahead = 0
        for x in self.levels[o.side][o.price]:
            if x.id == order_id:
                return ahead
            ahead += x.size
        raise BookError("book is inconsistent")                                                  # pragma: no cover

    def _refresh(self, side: int) -> None:
        lv = self.levels[side]
        self._best[side] = (max(lv) if side == BID else min(lv)) if lv else None

    # -- operations -------------------------------------------------------------------------------------------------------------------------------
    def _rest(self, owner: str, side: int, price: int, size: int, t: float, entered: int | None = None, oid: int | None = None) -> Resting:
        o = Resting(oid if oid is not None else self._next, owner, side, price, size, t, entered if entered is not None else size)
        if oid is None:
            self._next += 1
        self.orders[o.id] = o
        self.levels[side].setdefault(price, deque()).append(o)
        b = self._best[side]
        if b is None or (side == BID and price > b) or (side == ASK and price < b):
            self._best[side] = price
        return o

    def new_id(self) -> int:
        i = self._next
        self._next += 1
        return i

    def _match(self, side: int, size: int, limit: int | None, t: float, taker_id: int, taker_owner: str) -> tuple[list[Trade], int]:
        """Execute ``size`` against the opposite side (a buyer, ``side = BID``, takes asks) up to ``limit``; returns the trades and the unexecuted size."""
        opp = -side
        trades: list[Trade] = []
        self.stp = []
        bid0, ask0 = self._best[BID], self._best[ASK]
        while size > 0 and self.levels[opp]:
            price = self._best[opp]
            if limit is not None and ((side == BID and price > limit) or (side == ASK and price < limit)):
                break
            q = self.levels[opp][price]
            while size > 0 and q:
                head = q[0]
                if self.self_trade != "allow" and head.owner == "own" and taker_owner == "own":
                    if self.self_trade == "cancel_resting":                   # the resting own order is removed, the incoming one goes on
                        q.popleft()
                        del self.orders[head.id]
                        self.stp.append(("resting", head.id, head.size))
                        continue
                    self.stp.append(("taker", taker_id, size))                # the incoming own order is cancelled for what is left, nothing rests
                    size = 0
                    break
                take = min(size, head.size)
                head.size -= take
                size -= take
                trades.append(Trade(t, price, take, side, head.id, taker_id, head.owner, taker_owner, bid0, ask0))
                if head.size == 0:
                    q.popleft()
                    del self.orders[head.id]
                    if self.on_remove:
                        self.on_remove(head.id)
            if not q:
                del self.levels[opp][price]
                self._refresh(opp)
        return trades, size

    def add_limit(self, side: int, price: int, size: int, owner: str, t: float, oid: int | None = None) -> tuple[Resting | None, list[Trade], int]:
        """A limit order: executes what is marketable, rests the remainder at the back of its queue. Returns (resting order or None, trades, unexecuted size that rests)."""
        if size <= 0 or int(size) != size or int(price) != price:
            raise BookError("a limit order needs an integer price and a positive integer size")
        oid = self.new_id() if oid is None else oid
        trades, left = self._match(side, size, price, t, oid, owner)
        rest = self._rest(owner, side, price, left, t, entered=size, oid=oid) if left > 0 else None
        return rest, trades, left

    def add_market(self, side: int, size: int, owner: str, t: float, oid: int | None = None) -> tuple[list[Trade], int, int]:
        """A market order: executes against the book until it is filled or the book is empty. Returns (trades, unexecuted size, order id)."""
        if size <= 0 or int(size) != size:
            raise BookError("a market order needs a positive integer size")
        oid = self.new_id() if oid is None else oid
        trades, left = self._match(side, size, None, t, oid, owner)
        return trades, left, oid

    def cancel(self, order_id: int) -> Resting | None:
        o = self.orders.pop(order_id, None)
        if o is None:
            return None
        if self.on_remove:
            self.on_remove(order_id)
        q = self.levels[o.side][o.price]
        q.remove(o)
        if not q:
            del self.levels[o.side][o.price]
            self._refresh(o.side)
        return o

    def check(self) -> None:
        """The invariants: no crossed book, positive sizes, the order map and the level queues describe the same orders, and the best prices are the extremes of the levels."""
        b, a = self._best[BID], self._best[ASK]
        if b is not None and a is not None and b >= a:
            raise BookError(f"crossed book: bid {b} >= ask {a}")
        seen = 0
        for side in (BID, ASK):
            for price, q in self.levels[side].items():
                if not q:
                    raise BookError("empty level kept")
                for o in q:
                    if o.size <= 0 or o.price != price or o.side != side or self.orders.get(o.id) is not o:
                        raise BookError(f"inconsistent order {o.id}")
                    seen += 1
            ext = (max(self.levels[side]) if side == BID else min(self.levels[side])) if self.levels[side] else None
            if ext != self._best[side]:
                raise BookError("best price is stale")
        if seen != len(self.orders):
            raise BookError("order map and levels differ")


# ----------------------------------------------------------------------------------------------------------------------------------- the exogenous flow
@dataclass(frozen=True)
class ZIParams:
    """The zero-intelligence flow: the parameters of ``src/microstructure/lob.simulate_lob`` (rates per unit time) and the order sizes."""

    K: int = 5
    lam0: float = 1.0
    alpha: float = 0.6
    theta: float = 0.05
    mu: float = 0.5
    initial_depth: int = 8
    limit_size: int = 1
    market_size: int = 1
    mid0: int = 1000

    def __post_init__(self):
        if self.K < 1 or self.lam0 <= 0 or self.theta < 0 or self.mu < 0 or self.initial_depth < 1 or self.limit_size < 1 or self.market_size < 1 or self.mid0 < 100:
            raise ValueError("ZIParams out of range")


class ZIFlow:
    """Draws the next event of the exogenous flow from the current book. Own orders are never cancelled or hit by the flow's cancel events (the flow cancels ITS orders only)."""

    def __init__(self, book: LimitOrderBook, params: ZIParams, rng: np.random.Generator):
        self.book, self.p, self.rng = book, params, rng
        self.lam_k = params.lam0 * np.arange(1, params.K + 1, dtype=float) ** (-params.alpha)
        self.cum = np.cumsum(self.lam_k)
        self.bg: list[int] = []                                       # ids of the flow's resting orders, for O(1) uniform cancellation
        self.pos: dict[int, int] = {}
        book.on_remove = self._drop
        self.last_cancel: tuple | None = None                          # (side, price, size) of the latest cancelled order, for observers of level-2 changes
        m = params.mid0
        for off in (1, 2, 3):
            for _ in range(params.initial_depth):
                self._add(BID, m - off, 1, 0.0)
                self._add(ASK, m + off, 1, 0.0)

    def _add(self, side: int, price: int, size: int, t: float) -> None:
        o = self.book._rest("bg", side, price, size, t)                  # noqa: SLF001
        self.pos[o.id] = len(self.bg)
        self.bg.append(o.id)

    def _drop(self, oid: int) -> None:
        i = self.pos.pop(oid, None)
        if i is None:
            return
        last = self.bg.pop()
        if i < len(self.bg):
            self.bg[i] = last
            self.pos[last] = i

    def total_rate(self) -> float:
        return 2.0 * float(self.lam_k.sum()) + self.p.theta * len(self.bg) + 2.0 * self.p.mu

    def event(self, t: float) -> tuple[str, list[Trade]]:
        """Apply one event at time ``t`` (the caller already advanced the clock); returns the event kind and the trades it caused."""
        b, p, rng = self.book, self.p, self.rng
        self._replenish(t)
        tot_limit = 2.0 * float(self.lam_k.sum())
        rate_cancel = p.theta * len(self.bg)
        u = rng.random() * (tot_limit + rate_cancel + 2.0 * p.mu)
        trades: list[Trade] = []
        if u < tot_limit:
            buy = u < float(self.lam_k.sum())
            k = min(int(np.searchsorted(self.cum, u if buy else u - float(self.lam_k.sum()))) + 1, p.K)
            if buy:
                price = b.best_ask - k
                if price > 0:
                    self._add(BID, price, p.limit_size, t)
                kind = "limit_buy"
            else:
                price = b.best_bid + k
                self._add(ASK, price, p.limit_size, t)
                kind = "limit_sell"
        elif u < tot_limit + rate_cancel:
            oid = self.bg[int(rng.integers(len(self.bg)))]
            gone = b.orders[oid]
            self.last_cancel = (gone.side, gone.price, gone.size)
            b.cancel(oid)
            self._drop(oid)
            kind = "cancel"
        else:
            buy = (u - tot_limit - rate_cancel) < p.mu
            side = BID if buy else ASK
            trades, _left, _id = b.add_market(side, p.market_size, "bg", t)
            kind = "market_buy" if buy else "market_sell"
        self._replenish(t)
        return kind, trades

    def _replenish(self, t: float) -> None:
        """An emptied side is refilled one tick away from the other side's touch (as ``simulate_lob`` does)."""
        b = self.book
        if b.best_bid is None and b.best_ask is not None:
            for _ in range(self.p.initial_depth):
                self._add(BID, b.best_ask - 1 - 0, 1, t)
        elif b.best_ask is None and b.best_bid is not None:
            for _ in range(self.p.initial_depth):
                self._add(ASK, b.best_bid + 1, 1, t)
        elif b.best_bid is None and b.best_ask is None:                    # pragma: no cover  (cannot happen with the entry rules)
            for _ in range(self.p.initial_depth):
                self._add(BID, self.p.mid0 - 1, 1, t)
                self._add(ASK, self.p.mid0 + 1, 1, t)


# ----------------------------------------------------------------------------------------------------------------------------------- our orders
@dataclass(frozen=True)
class Latency:
    """Delays in simulation time units. ``jitter`` is the mean of an exponential extra delay added to each message (0 = deterministic)."""

    data: float = 0.0
    submit: float = 0.0
    cancel: float = 0.0
    jitter: float = 0.0

    def __post_init__(self):
        for k in ("data", "submit", "cancel", "jitter"):
            v = getattr(self, k)
            if not (isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(v) and v >= 0):
                raise ValueError(f"latency {k} must be a finite number >= 0")


@dataclass
class OwnFill:
    t: float
    price: int
    size: int
    liquidity: str              # "maker" (our resting order was hit) or "taker"
    mid_before: float
    bid_before: int | None
    ask_before: int | None


@dataclass
class OwnOrder:
    id: int
    side: int
    kind: str                   # "limit" or "market"
    size: int
    price: int | None
    t_decision: float
    t_arrival: float
    state: str = "new"
    filled: int = 0
    cancelled_size: int = 0
    reason: str = ""
    fills: list = field(default_factory=list)
    history: list = field(default_factory=list)          # (t, state)
    queue_ahead_on_arrival: int | None = None
    seen_mid: float = float("nan")                       # the mid the strategy saw (delayed by the data latency) when it decided
    true_mid_at_decision: float = float("nan")
    t_cancel_sent: float | None = None
    expire_at: float | None = None

    @property
    def remaining(self) -> int:
        return self.size - self.filled - self.cancelled_size

    @property
    def avg_price(self) -> float:
        f = sum(x.size for x in self.fills)
        return sum(x.price * x.size for x in self.fills) / f if f else float("nan")


class ExecutionSimulator:
    """Our orders in a book fed by the exogenous flow, with latency. All times are in the flow's time unit; one run is deterministic given the seed."""

    def __init__(self, params: ZIParams = ZIParams(), latency: Latency = Latency(), seed: int = 0, flow: bool = True, retain: float | None = None, self_trade: str = "allow"):
        if self_trade not in ("allow", "cancel_resting", "cancel_taker"):
            raise ValueError("self_trade must be allow, cancel_resting or cancel_taker")
        self.book = LimitOrderBook()
        self.book.self_trade = self_trade
        self.rng = np.random.default_rng(seed)
        if not isinstance(latency, Latency):
            raise ValueError(f"latency must be a Latency(data=, submit=, cancel=, jitter=), got {latency!r}: a bare number does not say which delay it is")
        self.params, self.latency = params, latency
        self.flow = ZIFlow(self.book, params, self.rng) if flow else None
        self.t = 0.0
        self.heap: list = []
        self._seq = 0
        self.orders: dict[int, OwnOrder] = {}
        self.snapshots: deque = deque()                           # (t, bid, bid_size, ask, ask_size)
        self.retain = (latency.data + latency.jitter * 20.0 + 1.0) if retain is None else retain
        self.trades: list[Trade] = []
        self.n_events = 0
        self.observer = None                                      # optional fn(sim, kind, trades) called after each exogenous event
        self._snap()

    # -- time ---------------------------------------------------------------------------------------------------------------------------------------
    def _push(self, t: float, kind: str, payload) -> None:
        self._seq += 1
        heapq.heappush(self.heap, (t, self._seq, kind, payload))

    def _delay(self, base: float) -> float:
        return base + (float(self.rng.exponential(self.latency.jitter)) if self.latency.jitter > 0 else 0.0)

    def _snap(self) -> None:
        b = self.book
        self.snapshots.append((self.t, b.best_bid, b.level_size(BID, b.best_bid) if b.best_bid is not None else 0, b.best_ask, b.level_size(ASK, b.best_ask) if b.best_ask is not None else 0))
        while len(self.snapshots) > 2 and self.snapshots[1][0] <= self.t - self.retain:
            self.snapshots.popleft()

    def view(self, t: float | None = None) -> dict:
        """What the strategy sees at time ``t``: the touch as it was ``latency.data`` earlier."""
        t = self.t if t is None else t
        cut = t - self.latency.data
        snap = self.snapshots[0]
        for s in self.snapshots:
            if s[0] <= cut:
                snap = s
            else:
                break
        _t, bb, bs, ba, asz = snap
        return {"as_of": snap[0], "bid": bb, "bid_size": bs, "ask": ba, "ask_size": asz, "mid": float("nan") if bb is None or ba is None else 0.5 * (bb + ba)}

    # -- our actions --------------------------------------------------------------------------------------------------------------------------------
    def submit(self, side: int, size: int, kind: str = "market", price: int | None = None, expire_after: float | None = None) -> OwnOrder:
        """Decide to send an order NOW (the current simulation time). It reaches the venue after the submission latency."""
        if side not in (BID, ASK) or kind not in ("limit", "market") or not (isinstance(size, (int, np.integer)) and not isinstance(size, bool) and size > 0):
            raise BookError("side is +1/-1, kind limit/market, size a positive integer")
        if kind == "limit" and (price is None or int(price) != price or price <= 0):
            raise BookError("a limit order needs a positive integer price")
        oid = self.book.new_id()
        arrive = self.t + self._delay(self.latency.submit)
        v = self.view()
        o = OwnOrder(oid, side, kind, int(size), None if price is None else int(price), self.t, arrive, seen_mid=v["mid"], true_mid_at_decision=self.book.mid())
        if expire_after is not None:
            o.expire_at = arrive + expire_after
        self.orders[oid] = o
        self._move(o, "new")
        self._move(o, "in_flight")
        self._push(arrive, "arrive", oid)
        return o

    def cancel(self, order: OwnOrder) -> None:
        """Send a cancel NOW; it takes effect after the cancel latency, if the order still rests then."""
        if order.state not in OPEN_STATES:
            return
        order.t_cancel_sent = self.t
        self._push(self.t + self._delay(self.latency.cancel), "cancel", order.id)

    def wake(self, t: float, fn) -> None:
        """Call ``fn(sim)`` when the clock reaches ``t`` (a strategy's own timer)."""
        self._push(max(t, self.t), "wake", fn)

    # -- bookkeeping --------------------------------------------------------------------------------------------------------------------------------
    def _move(self, o: OwnOrder, state: str) -> None:
        if o.history and state not in LEGAL[o.history[-1][1]] and state != o.history[-1][1]:
            raise BookError(f"illegal transition {o.history[-1][1]} -> {state} for order {o.id}")
        if not o.history and state != "new":
            raise BookError("an order starts as new")
        o.state = state
        o.history.append((self.t, state))

    def _apply(self, trades: list[Trade]) -> None:
        for tr in trades:
            self.trades.append(tr)
            for oid, liq in ((tr.maker_id, "maker"), (tr.taker_id, "taker")):
                o = self.orders.get(oid)
                owner = tr.maker_owner if liq == "maker" else tr.taker_owner
                if o is None or owner != "own":
                    continue
                mid = float("nan") if tr.bid_before is None or tr.ask_before is None else 0.5 * (tr.bid_before + tr.ask_before)
                o.fills.append(OwnFill(tr.t, tr.price, tr.size, liq, mid, tr.bid_before, tr.ask_before))
                o.filled += tr.size
                if o.remaining == 0:
                    self._move(o, "filled")
                elif o.state in ("in_flight", "working", "partial"):
                    self._move(o, "partial")

    def _arrive(self, o: OwnOrder) -> None:
        if o.state not in OPEN_STATES:
            return
        if o.kind == "market":
            trades, left, _ = self.book.add_market(o.side, o.size, "own", self.t, oid=o.id)
            self._apply(trades)
            self._self_trade_actions()
            if left > 0:
                o.cancelled_size += left
                o.reason = "the book had no more liquidity: the rest of the market order is cancelled"
                self._move(o, "cancelled")
        else:
            rest, trades, left = self.book.add_limit(o.side, o.price, o.size, "own", self.t, oid=o.id)
            self._apply(trades)
            self._self_trade_actions()
            if rest is not None and o.state in OPEN_STATES:
                o.queue_ahead_on_arrival = self.book.queue_ahead(o.id)
                if o.state == "in_flight":
                    self._move(o, "working")
                if o.expire_at is not None:
                    self._push(o.expire_at, "expire", o.id)

    def _self_trade_actions(self) -> None:
        """Book the cancellations the venue made to stop an own order trading with another own order."""
        for kind, oid, size in self.book.stp:
            o = self.orders[oid]
            o.cancelled_size += size
            o.reason = "self-trade prevention: the resting order was cancelled" if kind == "resting" else "self-trade prevention: the incoming order was cancelled for the rest"
            self._move(o, "cancelled")
        self.book.stp = []

    def _remove(self, o: OwnOrder, state: str, reason: str) -> None:
        r = self.book.cancel(o.id)
        if r is not None:
            o.cancelled_size += r.size
        o.reason = reason
        self._move(o, state)

    # -- the loop -----------------------------------------------------------------------------------------------------------------------------------
    def run_until(self, t_end: float, max_events: int = 10_000_000) -> None:
        if not math.isfinite(t_end):
            raise BookError("t_end must be finite")
        if t_end < self.t:                                                   # the clock never runs backwards: asking for a time already passed does nothing
            return
        while True:
            nxt_own = self.heap[0][0] if self.heap else math.inf
            nxt_bg = math.inf
            if self.flow is not None:
                nxt_bg = self.t + float(self.rng.exponential(1.0 / self.flow.total_rate()))
            t = min(nxt_own, nxt_bg)
            if t > t_end:
                self.t = t_end
                self._snap()
                return
            if self.n_events >= max_events:
                raise BookError("event cap reached")
            if nxt_own <= nxt_bg:
                _t, _s, kind, payload = heapq.heappop(self.heap)
                self.t = max(self.t, _t)
                if kind == "arrive":
                    self._arrive(self.orders[payload])
                elif kind == "cancel":
                    o = self.orders[payload]
                    if o.state in ("working", "partial"):
                        self._remove(o, "cancelled", "cancelled by the strategy")
                elif kind == "expire":
                    o = self.orders[payload]
                    if o.state in ("working", "partial"):
                        self._remove(o, "expired", "time in force elapsed")
                elif kind == "wake":
                    payload(self)
            else:
                self.t = nxt_bg
                _kind, trades = self.flow.event(self.t)
                self._apply(trades)
                if self.observer:
                    self.observer(self, _kind, trades)
            self.n_events += 1
            self._snap()

    def check(self) -> None:
        """Book invariants and the order identities: executed + cancelled + resting = entered; every history uses legal transitions."""
        self.book.check()
        for o in self.orders.values():
            resting = self.book.orders[o.id].size if o.id in self.book.orders else 0
            if o.filled + o.cancelled_size + resting != o.size and o.state not in ("new", "in_flight"):
                raise BookError(f"order {o.id}: filled {o.filled} + cancelled {o.cancelled_size} + resting {resting} != {o.size}")
            for (_, a), (_, b) in zip(o.history, o.history[1:]):
                if b != a and b not in LEGAL[a]:
                    raise BookError(f"order {o.id}: illegal transition {a} -> {b}")


# ----------------------------------------------------------------------------------------------------------------------------------- queue tracking from level-2 data
QUEUE_MODELS = ("pro_rata", "all_ahead", "all_behind")


class QueueTracker:
    """The queue position of a resting limit order as a backtest on level-2 data can estimate it: from the level size seen when the order joined, and afterwards the trades at the level and the
    decreases of its size that are not trades (cancellations), under an ASSUMPTION about where the cancellations were.

    ``pro_rata``   a cancelled unit was ahead of us with probability ``ahead / (level size excluding our order)``; the tracker keeps the expected ``ahead`` (a fractional number);
    ``all_ahead``  every cancel was ahead of us (optimistic: the order moves up fastest);
    ``all_behind`` no cancel was ahead of us (conservative: only trades move the order up).
    Trades at the level consume the queue ahead first, then our order."""

    @checked_counts(finite=('size',))
    def __init__(self, ahead: float, size: int, model: str = "pro_rata"):
        if model not in QUEUE_MODELS:
            raise ValueError(f"model must be one of {QUEUE_MODELS}")
        self.ahead, self.size, self.filled, self.model = float(ahead), int(size), 0, model

    @property
    def remaining(self) -> int:
        return self.size - self.filled

    def on_trade(self, volume: float) -> float:
        """A trade of ``volume`` at our price: queue ahead goes first. Returns the size filled to us."""
        v = float(volume)
        use = min(v, self.ahead)
        self.ahead -= use
        v -= use
        got = min(v, self.remaining)
        self.filled += int(got)
        return got

    def on_cancel(self, volume: float, level_size_before: float) -> None:
        """``volume`` was cancelled from the level whose size was ``level_size_before`` (it includes our remaining size)."""
        if self.model == "all_behind" or volume <= 0:
            return
        if self.model == "all_ahead":
            self.ahead = max(self.ahead - volume, 0.0)
            return
        others = max(level_size_before - self.remaining, 1e-12)
        self.ahead = max(self.ahead - volume * min(self.ahead / others, 1.0), 0.0)
