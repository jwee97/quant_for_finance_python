"""Exchange-specific trading rules (S19.0.22): tick size tables, lot sizes, minimum notional, price bands, trading sessions and short-sale rules, checked on orders and on fills.

A backtest that fills at a price the venue cannot quote (off the tick grid, outside the daily band), outside the session, in a size below the lot or in a short sale the venue forbids has executed something
that could not have been executed. This module answers, exactly: is this order valid under these rules, what is the nearest valid price, and which of these fills could not have happened.

* **Ticks.** A :class:`TickRule` is a table ``(price from, tick)``; the tick in force at a price is that of the last row whose lower bound is at most the price. Prices are compared in exact decimal
  arithmetic (``Decimal`` of the shortest repr), so ``0.07`` is on the 0.01 grid and ``0.1 + 0.2`` is not on the 0.1 grid only when it really is not (``round_to_tick`` rounds to the grid instead of
  testing floats). A buy limit is rounded DOWN and a sell limit UP by default (never a price more aggressive than the one asked for).
* **Bands.** ``band_pct`` around a reference price gives ``[lower, upper]``, rounded INWARD to the tick grid. A limit price outside it is rejected (``band_action = "reject"``) or clamped.
* **Sessions.** The calendar's business days and its session hours (``src/instruments/calendars.py``): closed on weekends and holidays (the rule-based holidays; one-off closures are not in them) and outside
  the session; early closes are NOT modelled.
* **Short sales.** ``allowed``, ``banned``, or ``above_bid_when_restricted``: while a short-sale restriction is in force a short sale must be priced above the best bid (the form of the alternative uptick
  rule); the restriction trigger is an input, not modelled.

The templates in :data:`TEMPLATES` are ILLUSTRATIVE configurations. Only the following were checked against a source in this work: the US base minimum increment of 0.01 for orders priced at or above
1.00 and 0.0001 below it (Regulation NMS Rule 612; the 2024 amendment that adds a half-cent tick for some stocks is NOT included and its compliance date was being revised: confirm before using a US
equity template for a date after it). Band percentages, lot sizes, session hours and the short-sale rule of the templates are examples to be replaced by the venue's own dated rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal

import pandas as pd

from ..instruments.calendars import get_calendar
from src.utils.timeparse import as_timestamp

SHORT_RULES = ("allowed", "banned", "above_bid_when_restricted")
ORDER_TYPES = ("limit", "market")
CODES = ("TICK", "LOT", "MIN_NOTIONAL", "MAX_SIZE", "BAND", "SESSION", "SHORT_SALE", "PRICE")


MAX_PRICE, MAX_QUANTITY = 1e12, 1e15                  # decimal arithmetic is exact only within its precision: a price or size beyond these is refused, not computed


def _d(x) -> Decimal:
    return Decimal(repr(float(x))) if not isinstance(x, Decimal) else x


def _price(x, name: str = "price") -> float:
    """A finite positive price no larger than MAX_PRICE (a number, not a bool or string)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not (0.0 < float(x) <= MAX_PRICE):
        raise ValueError(f"{name} must be a number in (0, {MAX_PRICE:g}]")
    return float(x)


def _size(x, name: str = "quantity") -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not (0.0 < float(x) <= MAX_QUANTITY):
        raise ValueError(f"{name} must be a number in (0, {MAX_QUANTITY:g}]")
    return float(x)


@dataclass(frozen=True)
class TickRule:
    """``table`` is ``((price_from, tick), ...)`` ascending, the first ``price_from`` being 0."""

    table: tuple

    def __post_init__(self):
        t = self.table
        if not t or float(t[0][0]) != 0.0 or any(float(a[0]) >= float(b[0]) for a, b in zip(t, t[1:])) or any(float(x[1]) <= 0 for x in t):
            raise ValueError("a tick table starts at price 0, has strictly ascending lower bounds and positive ticks")

    def tick(self, price) -> Decimal:
        p = _d(price)
        out = _d(self.table[0][1])
        for lo, tk in self.table:
            if p >= _d(lo):
                out = _d(tk)
        return out


@dataclass(frozen=True)
class ExchangeRules:
    name: str
    tick: TickRule
    lot_size: float = 1.0
    min_notional: float = 0.0
    max_order_size: float | None = None
    band_pct: float | None = None
    band_action: str = "reject"
    calendar: str = "WEEKDAY"
    short_sale: str = "allowed"
    source: str = "illustrative: not verified against the venue's current rulebook"

    def __post_init__(self):
        if self.lot_size <= 0 or self.min_notional < 0 or (self.band_pct is not None and not 0 < self.band_pct < 1) or self.band_action not in ("reject", "clamp") or self.short_sale not in SHORT_RULES:
            raise ValueError("lot_size > 0, min_notional >= 0, 0 < band_pct < 1, band_action reject/clamp, short_sale in " + str(SHORT_RULES))
        get_calendar(self.calendar)


TEMPLATES: dict[str, ExchangeRules] = {
    "us_equity_base": ExchangeRules("US equity (base Rule 612 ticks)", TickRule(((0, 0.0001), (1, 0.01))), lot_size=1.0, band_pct=0.10, calendar="US", short_sale="above_bid_when_restricted",
                                    source="ticks: Regulation NMS Rule 612 base increments (0.0001 below 1.00, 0.01 from 1.00), checked by search; band, lot, calendar and short-sale rule are ILLUSTRATIVE"),
    "tick_0_05_lot_100": ExchangeRules("Generic: 0.05 tick, round lots of 100", TickRule(((0, 0.05),)), lot_size=100.0, min_notional=0.0, band_pct=0.20, calendar="WEEKDAY", short_sale="banned"),
    "crypto_perp": ExchangeRules("Generic crypto perpetual: 0.1 tick, lot 0.001", TickRule(((0, 0.1),)), lot_size=0.001, calendar="24x7", short_sale="allowed"),
}


def round_to_tick(price, rules: ExchangeRules, direction: str = "nearest") -> float:
    """``direction``: ``down`` (a buy limit), ``up`` (a sell limit) or ``nearest``. Exact decimal arithmetic; the tick used is the one at the ORIGINAL price (a table boundary is not crossed by rounding)."""
    price = _price(price)
    p = _d(price)
    tk = rules.tick.tick(p)
    q = p / tk
    mode = {"down": ROUND_FLOOR, "up": ROUND_CEILING, "nearest": ROUND_HALF_EVEN}[direction]
    n = q.to_integral_value(rounding=mode)
    return float(n * tk)


def on_tick(price, rules: ExchangeRules) -> bool:
    p = _d(_price(price))
    return (p % rules.tick.tick(p)) == 0


def band_limits(ref_price, rules: ExchangeRules) -> tuple[float, float] | None:
    """The lowest and highest valid prices: ``ref (1 -/+ band)`` rounded inward to the grid."""
    if rules.band_pct is None:
        return None
    ref_price = _price(ref_price, "ref_price")
    lo, hi = _d(ref_price) * (1 - _d(rules.band_pct)), _d(ref_price) * (1 + _d(rules.band_pct))
    tl, th = rules.tick.tick(lo), rules.tick.tick(hi)
    return float((lo / tl).to_integral_value(ROUND_CEILING) * tl), float((hi / th).to_integral_value(ROUND_FLOOR) * th)


def session_phase(ts, rules: ExchangeRules) -> str:
    """``regular`` inside the session of a business day, else ``closed``. ``ts`` is UTC (tz-naive), the platform's convention."""
    t = as_timestamp(ts)
    cal = get_calendar(rules.calendar)
    # the session that contains t starts on the local date of t or the previous one (overnight sessions)
    for day in (t.normalize() - pd.Timedelta(days=1), t.normalize(), t.normalize() + pd.Timedelta(days=1)):
        if cal.is_business_day(day):
            lo, hi = cal.session_bounds(day)
            if lo <= t < hi:
                return "regular"
    return "closed"


@dataclass
class OrderCheck:
    ok: bool
    rejections: list = field(default_factory=list)
    adjusted: dict = field(default_factory=dict)


def check_order(rules: ExchangeRules, side: int, quantity: float, price: float | None = None, order_type: str = "limit", ts=None, ref_price: float | None = None, position: float = 0.0,
                short_restricted: bool = False, best_bid: float | None = None) -> OrderCheck:
    """Validate one order. ``side`` +1 buy / -1 sell; ``quantity`` positive. A rule that can be satisfied by rounding (tick, lot) is reported with the adjusted value; a rule that cannot (session, band when
    rejecting, a banned short) rejects."""
    if side not in (1, -1) or order_type not in ORDER_TYPES or not (isinstance(quantity, (int, float)) and not isinstance(quantity, bool) and quantity > 0):
        raise ValueError("side +1/-1, order_type limit/market, quantity positive")
    _size(quantity)
    if price is not None:
        _price(price)
    if ref_price is not None:
        _price(ref_price, "ref_price")
    rej, adj = [], {}
    if order_type == "limit":
        if price is None or not price > 0:
            rej.append({"code": "PRICE", "text": "a limit order needs a positive price"})
        else:
            if not on_tick(price, rules):
                adj["price"] = round_to_tick(price, rules, "down" if side == 1 else "up")
                rej.append({"code": "TICK", "text": f"price {price!r} is not on the {float(rules.tick.tick(price))} grid; the nearest passive price is {adj['price']}", "adjustable": True})
            if rules.band_pct is not None:
                if ref_price is None or not ref_price > 0:
                    rej.append({"code": "BAND", "text": "a price band needs a reference price"})
                else:
                    lo, hi = band_limits(ref_price, rules)
                    if price < lo or price > hi:
                        if rules.band_action == "clamp":
                            adj["price"] = min(max(adj.get("price", price), lo), hi)
                            rej.append({"code": "BAND", "text": f"price {price} is outside [{lo}, {hi}]; clamped to {adj['price']}", "adjustable": True})
                        else:
                            rej.append({"code": "BAND", "text": f"price {price} is outside the band [{lo}, {hi}] around {ref_price}"})
    lots = _d(quantity) / _d(rules.lot_size)
    if lots != lots.to_integral_value():
        adj["quantity"] = float(lots.to_integral_value(ROUND_FLOOR) * _d(rules.lot_size))
        rej.append({"code": "LOT", "text": f"quantity {quantity} is not a multiple of the lot {rules.lot_size}; rounded down to {adj['quantity']}", "adjustable": True})
        if adj["quantity"] == 0:
            rej[-1]["adjustable"] = False
    if rules.max_order_size is not None and quantity > rules.max_order_size:
        rej.append({"code": "MAX_SIZE", "text": f"quantity {quantity} exceeds the maximum order size {rules.max_order_size}"})
    px = price if price is not None else ref_price
    if rules.min_notional > 0 and px is not None and quantity * px < rules.min_notional:
        rej.append({"code": "MIN_NOTIONAL", "text": f"notional {quantity * px:g} is below the minimum {rules.min_notional:g}"})
    if ts is not None and session_phase(ts, rules) != "regular":
        rej.append({"code": "SESSION", "text": f"{as_timestamp(ts)} is outside the {rules.calendar} session"})
    if side == -1 and quantity > position:                                                         # the part of the sale that is not covered by the position is a short sale
        if rules.short_sale == "banned":
            rej.append({"code": "SHORT_SALE", "text": "short sales are banned under these rules"})
        elif rules.short_sale == "above_bid_when_restricted" and short_restricted:
            if order_type == "market" or price is None or best_bid is None or not price > best_bid:
                rej.append({"code": "SHORT_SALE", "text": "a short sale under a restriction must be a limit order priced above the best bid"})
    fatal = [r for r in rej if not r.get("adjustable")]
    return OrderCheck(ok=not rej, rejections=rej, adjusted={} if fatal else adj)


def check_fills(rules: ExchangeRules, fills: pd.DataFrame, ref_prices: pd.Series | None = None) -> pd.DataFrame:
    """Which fills of a backtest could not have happened. ``fills`` has ``ts``, ``quantity`` (signed) and ``price``; optional ``ref_price`` per row (or ``ref_prices`` indexed like ``fills``). Returns one row per
    violation: index, code and text. Checks the grid (a fill at a non-grid price is allowed only if it is a mid or an average: set ``price_is_quote`` False to skip), the band, the session and the lot."""
    rows = []
    for i, r in fills.iterrows():
        if float(r["quantity"]) == 0.0:
            continue                                                                       # a zero-size row is not a fill
        q, px = _size(abs(float(r["quantity"]))), _price(float(r["price"]), "fill price")
        if r.get("price_is_quote", True) and not on_tick(px, rules):
            rows.append({"index": i, "code": "TICK", "text": f"fill price {px} is off the {float(rules.tick.tick(px))} grid"})
        lots = _d(q) / _d(rules.lot_size)
        if lots != lots.to_integral_value():
            rows.append({"index": i, "code": "LOT", "text": f"fill quantity {q} is not a multiple of {rules.lot_size}"})
        if rules.band_pct is not None:
            ref = r.get("ref_price") if "ref_price" in fills.columns else (None if ref_prices is None else ref_prices.get(i))
            if ref is not None and ref == ref:
                lo, hi = band_limits(ref, rules)
                if px < lo or px > hi:
                    rows.append({"index": i, "code": "BAND", "text": f"fill price {px} is outside [{lo}, {hi}]"})
        if "ts" in fills.columns and session_phase(r["ts"], rules) != "regular":
            rows.append({"index": i, "code": "SESSION", "text": f"fill at {r['ts']} is outside the session"})
    return pd.DataFrame(rows, columns=["index", "code", "text"])


def describe(rules: ExchangeRules) -> dict:
    return {"name": rules.name, "tick_table": [[float(a), float(b)] for a, b in rules.tick.table], "lot_size": rules.lot_size, "min_notional": rules.min_notional, "max_order_size": rules.max_order_size,
            "band_pct": rules.band_pct, "band_action": rules.band_action, "calendar": rules.calendar, "short_sale": rules.short_sale, "source": rules.source}

