"""Settlement cycles and unsettled cash (S19.0.20).

A trade made on date ``T`` settles ``n`` business days later (``T+n``) on the settlement calendar of its market; until then the cash (or the securities) is in transit. The platform's ledger books cash on
the TRADE date; this module is the report of what was still unsettled on any date, and the buying power of a CASH account that may spend only settled money.

* **The settlement calendar is not the trading calendar.** ``"US"`` here is the US EQUITY SETTLEMENT calendar: the NYSE-style trading holidays PLUS Columbus Day (second Monday of October) and Veterans Day
  (11 November), on which the equity market is open but NSCC and DTC are open WITHOUT providing settlement services (VERIFIED in DTCC's published holiday schedules and important notices of 2016, 2020, 2023 and
  2025 found by search; the rule for earlier years and the observance of Veterans Day when it falls on a weekend are NOT verified: a Sunday date is taken on the Monday and a Saturday one is ignored, the
  Federal Reserve convention). So a trade on Friday 2024-10-11 at T+1 settles on Tuesday 2024-10-15. ``"US_TRADING"`` is the trading calendar. Other names are the platform's calendars.
* :func:`settlement_date`: ``add_business_days`` on the calendar (``src/instruments/calendars.py``): a Friday trade at ``T+1`` settles on Monday, a trade before a holiday skips it.
* :data:`CYCLES`: effective-dated cycles. VERIFIED by search against SEC sources: US equities moved from T+3 to T+2 for trades on or after 2017-09-05 and to T+1 from 2024-05-28 (Rule 15c6-1). The earlier T+3
  start year is not used (sources disagree). The other entries are ILLUSTRATIVE conventions to be replaced by the venue's rule: US Treasuries T+1, FX spot T+2, futures and crypto T+0 (daily variation margin
  or immediate).
* :class:`SettlementBook`: trades ``(trade_date, currency, amount)`` (signed cash: negative for a purchase) with their settle dates. ``cash_trade_date(on)`` is the sum of all trades up to ``on``;
  ``settled_cash(on)`` the sum of trades that have settled; ``unsettled(on)`` the difference. **Identity (exact): settled + unsettled = trade-date cash.**
* :func:`cash_account_buying_power`: a cash account may buy only with settled cash (plus the proceeds of a sale only after they settle); a purchase that needs unsettled proceeds is reported as a good-faith
  violation. Margin accounts are not modelled here.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from ..instruments.calendars import TradingCalendar, get_calendar, nth_weekday
from src.utils.timeparse import as_timestamp

# asset class -> ((effective from, business days), ...) ascending
CYCLES: dict[str, tuple] = {
    "us_equity": ((None, 3), ("2017-09-05", 2), ("2024-05-28", 1)),
    "us_treasury": ((None, 1),),
    "fx_spot": ((None, 2),),
    "futures": ((None, 0),),
    "crypto": ((None, 0),),
}
SOURCES = {"us_equity": "verified (SEC Rule 15c6-1 amendments: T+2 from 2017-09-05, T+1 from 2024-05-28); the T+3 era start is not used",
           "us_treasury": "illustrative", "fx_spot": "illustrative (USD/CAD and some pairs settle T+1)", "futures": "illustrative (margin is settled daily)", "crypto": "illustrative (on-chain or exchange-internal settlement)"}


@lru_cache(maxsize=None)
def _us_settlement_calendar() -> TradingCalendar:
    base = get_calendar("US")
    extra: set[dt.date] = set()
    for year in range(1990, 2101):
        extra.add(nth_weekday(year, 10, 0, 2))                                     # Columbus Day
        v = dt.date(year, 11, 11)                                                  # Veterans Day: Sunday -> Monday; Saturday: no closure (Federal Reserve convention, not verified)
        if v.weekday() < 5:
            extra.add(v)
        elif v.weekday() == 6:
            extra.add(v + dt.timedelta(days=1))
    return TradingCalendar(name="US", extra_holidays=frozenset(extra), session=base.session)


def settlement_calendar(name: str = "US") -> TradingCalendar:
    """The calendar a settlement date is counted on (see the module docstring): ``US`` is the equity settlement calendar, ``US_TRADING`` the trading one, anything else a platform calendar."""
    if name == "US":
        return _us_settlement_calendar()
    if name == "US_TRADING":
        return get_calendar("US")
    return get_calendar(name)


def settlement_lag(asset_class: str, trade_date) -> int:
    """The number of business days between a trade and its settlement for ``asset_class`` on ``trade_date`` (the cycle in force on the trade date)."""
    if asset_class not in CYCLES:
        raise ValueError(f"asset_class must be one of {sorted(CYCLES)}")
    t = as_timestamp(trade_date, naive=True)
    n = CYCLES[asset_class][0][1]
    for start, lag in CYCLES[asset_class]:
        if start is not None and t >= as_timestamp(start, naive=True):
            n = lag
    return n


def settlement_date(trade_date, lag: int, calendar: str = "US") -> pd.Timestamp:
    """``trade_date`` plus ``lag`` business days on ``calendar`` (a trade date that is not a business day settles from the next business day)."""
    if not isinstance(lag, int) or isinstance(lag, bool) or lag < 0:
        raise ValueError("lag must be a non-negative integer")
    cal = settlement_calendar(calendar)
    d = cal.next_business_day(as_timestamp(trade_date, name="trade_date", naive=True, required=True).normalize(), include_self=True)
    return cal.add_business_days(d, lag) if lag else d


@dataclass
class SettlementBook:
    calendar: str = "US"
    trades: list = field(default_factory=list)

    def add(self, trade_date, currency: str, amount: float, lag: int, label: str = "") -> pd.Timestamp:
        """Record a cash flow made on ``trade_date`` (signed: a purchase is negative) settling ``lag`` business days later; returns the settle date."""
        sd = settlement_date(trade_date, lag, self.calendar)
        self.trades.append({"trade_date": as_timestamp(trade_date, naive=True).normalize(), "settle_date": sd, "currency": currency, "amount": float(amount), "label": label})
        return sd

    def _sum(self, on, ccy, settled: bool | None) -> float:
        on = as_timestamp(on, naive=True).normalize()
        out = 0.0
        for t in self.trades:
            if t["trade_date"] > on or (ccy is not None and t["currency"] != ccy):
                continue
            if settled is None or (settled and t["settle_date"] <= on) or (not settled and t["settle_date"] > on):
                out += t["amount"]
        return out

    def cash_trade_date(self, on, ccy: str | None = None) -> float:
        return self._sum(on, ccy, None)

    def settled_cash(self, on, ccy: str | None = None) -> float:
        return self._sum(on, ccy, True)

    def unsettled(self, on, ccy: str | None = None) -> float:
        return self._sum(on, ccy, False)

    def report(self, on) -> dict:
        ccys = sorted({t["currency"] for t in self.trades})
        rows = {c: {"trade_date_cash": self.cash_trade_date(on, c), "settled": self.settled_cash(on, c), "unsettled": self.unsettled(on, c)} for c in ccys}
        gap = max([abs(r["trade_date_cash"] - r["settled"] - r["unsettled"]) for r in rows.values()] or [0.0])
        return {"on": str(as_timestamp(on, naive=True).date()), "by_currency": rows, "identity_gap": gap}


def cash_account_buying_power(book: SettlementBook, on, ccy: str = "USD", opening_settled: float = 0.0) -> dict:
    """What a cash account can spend on ``on``: its opening settled cash plus the trades that have settled (purchases settle out of it at their settle date, sales add to it at theirs). Purchases already
    made but not yet settled have reduced nothing yet, so the available amount is the settled cash LESS the purchases that are still to settle (they are already committed)."""
    settled = opening_settled + book.settled_cash(on, ccy)
    committed = -sum(t["amount"] for t in book.trades if t["currency"] == ccy and t["trade_date"] <= as_timestamp(on, naive=True).normalize() and t["settle_date"] > as_timestamp(on, naive=True).normalize() and t["amount"] < 0)
    pending_sales = sum(t["amount"] for t in book.trades if t["currency"] == ccy and t["trade_date"] <= as_timestamp(on, naive=True).normalize() and t["settle_date"] > as_timestamp(on, naive=True).normalize() and t["amount"] > 0)
    return {"settled_cash": float(settled), "committed_to_settling_purchases": float(committed), "available_to_buy": float(max(settled - committed, 0.0)), "unsettled_sale_proceeds_not_spendable": float(pending_sales)}
