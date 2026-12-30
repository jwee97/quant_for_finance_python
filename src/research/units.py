"""Currency and unit normalisation (MASTER_SPEC S5.1.10): typed money, point-in-time exchange rates with conversion timestamps, explicit missing/stale policy, unit conventions and multi-currency valuation.

What already existed and is reused. ``ml.alloc_fx`` converts a multi-currency *return panel* (base units per unit of the local currency, with an availability time per rate and a stale limit in days);
``ledger.currency.CurrencyConverter`` finds a conversion path from observed pair marks (BFS) but has no time dimension; ``fundamentals.lab.fxconv`` translates statements. None of them stamps a conversion
with the rate's observation time and availability, none refuses a stale rate by an explicit policy at instant resolution, and none stops a value that is already in the base currency from being
converted a second time. This module adds exactly that, and bridges to the first two (``FxRateBook.from_fx_table``, ``FxRateBook.converter``) instead of duplicating them.

Conventions (stated, tested).

* A rate is stored as ``base_per_unit``: units of the book's base currency per one unit of the currency (EUR 1.10 against USD). A pair rate ``dst`` per ``src`` is ``base_per_src / base_per_dst`` (triangulation
  through the base; the book never invents a cross that its series do not imply).
* Point in time. A rate observed at ``valid_time`` and public from ``available_at`` (``available_at >= valid_time``) is usable at instant ``at`` iff ``available_at <= at``. A conversion never uses a later rate.
  ``rate_age = at - valid_time``.
* Missing/stale policy (``StalePolicy``): ``refuse`` (a rate older than ``fresh_within`` is an error), ``carry_forward`` (a rate older than ``fresh_within`` but not older than ``max_age`` is used and the
  conversion is flagged ``stale=True``); a rate older than ``max_age`` or no rate at all is always an error. There is no default: the caller states the policy. A missing rate is never guessed.
* Money is ``(amount, currency)``; adding two currencies is an error; ``convert`` of money already in the target currency is a recorded no-op (rate exactly 1, flagged ``noop``), so converting twice can not
  change a value; converting A -> B -> A returns the amount to within floating-point rounding (checked by :func:`roundtrip_error`) because both legs use the same rate book at the same instant.
* Return units: ``decimal`` (0.01 = 1%), ``percent`` (1.0 = 1%), ``bps`` (100 = 1%); conversion helpers refuse unknown units; a contract carries the unit tag beside the value.
* Notional of a position = ``quantity * price * contract_multiplier`` in the PRICE currency; valuation in the base currency converts that one number.
* Valuation is reconciled: the base total equals the sum of the converted parts, and equals the conversion of the per-currency subtotals (two different routes through the rate book, tolerance 1e-9 relative).

Not modelled: FX forwards/hedge carry, cross-currency basis, settlement-date (T+2) versus trade-date rates (the caller chooses ``at``), rounding to currency minor units, historical redenominations, and the
(un)availability of a real FX history on this platform: nothing is fetched here. Rates are caller-supplied; tests use hand-computed rates.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pandas as pd

from ..utils.timeparse import refuse_naive_clock_time

from ..utils.timefields import time_fields
from ..utils.timeparse import parse_duration, parse_time

CCY = re.compile(r"^[A-Z][A-Z0-9]{1,9}\Z")
SCALES = {"decimal": 1.0, "percent": 1e-2, "bps": 1e-4}
STALE_MODES = ("refuse", "carry_forward")


class UnitError(ValueError):
    """A value whose unit or currency is wrong, mixed or missing."""


class FxUnavailable(UnitError):
    """No usable exchange rate under the stated policy."""


def check_currency(c) -> str:
    if not isinstance(c, str) or not CCY.match(c):
        raise UnitError(f"currency {c!r} is not an upper-case code such as USD")
    return c


def _finite_number(x) -> bool:
    """A real, finite, non-bool int/float. A 400-digit integer is not representable as a float and is refused here (``UnitError`` for the caller), never ``OverflowError``."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(float(x))
    except OverflowError:
        return False


# ------------------------------------------------------------------------------------------------------------------------------ return units
def to_decimal(value: float, scale: str) -> float:
    """A return/rate given in ``scale`` as a decimal fraction (1.5 percent -> 0.015; 150 bps -> 0.015)."""
    if scale not in SCALES:
        raise UnitError(f"scale must be one of {list(SCALES)}, got {scale!r}")
    if not _finite_number(value):
        raise UnitError("value must be a finite number")
    v = float(value)
    out = v * SCALES[scale]
    if not math.isfinite(out):
        raise UnitError("the converted value overflows")
    return out


def from_decimal(value: float, scale: str) -> float:
    if scale not in SCALES:
        raise UnitError(f"scale must be one of {list(SCALES)}, got {scale!r}")
    if not _finite_number(value):
        raise UnitError("value must be a finite number")
    out = float(value) / SCALES[scale]
    if not math.isfinite(out):
        raise UnitError("the converted value overflows")
    return out


def convert_scale(value: float, src: str, dst: str) -> float:
    return from_decimal(to_decimal(value, src), dst)


# ------------------------------------------------------------------------------------------------------------------------------ money and positions
@dataclass(frozen=True)
class Money:
    amount: float
    currency: str

    def __post_init__(self):
        check_currency(self.currency)
        if not _finite_number(self.amount):
            raise UnitError("money amount must be a finite number")

    def __add__(self, other: "Money") -> "Money":
        if not isinstance(other, Money) or other.currency != self.currency:
            raise UnitError(f"cannot add {getattr(other, 'currency', type(other).__name__)} to {self.currency}: convert first")
        return Money(self.amount + other.amount, self.currency)

    def __neg__(self) -> "Money":
        return Money(-self.amount, self.currency)

    def scaled(self, k: float) -> "Money":
        if not _finite_number(k):
            raise UnitError("a scale factor must be a finite number")
        return Money(self.amount * float(k), self.currency)


@dataclass(frozen=True)
class Position:
    """``quantity`` units (or contracts) of an instrument priced in ``currency`` per unit, with a contract multiplier (currency units per price point per contract)."""

    symbol: str
    quantity: float
    price: float
    currency: str
    multiplier: float = 1.0
    allow_negative_price: bool = False        # negative prices are real for some instruments (WTI futures settled at -37.63 USD on 20 April 2020; some spreads and rates): declare it, the default stays strict

    def __post_init__(self):
        check_currency(self.currency)
        for name in ("quantity", "price", "multiplier"):
            v = getattr(self, name)
            if not _finite_number(v):
                raise UnitError(f"{name} must be a finite number")
        if not isinstance(self.allow_negative_price, bool):
            raise UnitError("allow_negative_price must be a boolean")
        if self.multiplier <= 0:
            raise UnitError("multiplier must be positive")
        if self.price < 0 and not self.allow_negative_price:
            raise UnitError("price must not be negative (set allow_negative_price=True for an instrument whose contract allows it)")

    def notional(self) -> Money:
        """Signed notional in the price currency: ``quantity * price * multiplier``."""
        amount = float(self.quantity) * float(self.price) * float(self.multiplier)
        if not math.isfinite(amount):
            raise UnitError("the notional overflows")
        return Money(amount, self.currency)


@dataclass(frozen=True)
class StalePolicy:
    mode: str
    fresh_within: pd.Timedelta = pd.Timedelta(days=1)
    max_age: pd.Timedelta = pd.Timedelta(days=5)

    def __post_init__(self):
        if self.mode not in STALE_MODES:
            raise UnitError(f"stale mode must be one of {list(STALE_MODES)}: there is no default")
        for f in ("fresh_within", "max_age"):                         # a bare number would be read by pandas as nanoseconds: a Timedelta or a string with a unit is required
            object.__setattr__(self, f, parse_duration(getattr(self, f), f, UnitError))
        if self.fresh_within < pd.Timedelta(0) or self.max_age < self.fresh_within:
            raise UnitError("need 0 <= fresh_within <= max_age")


@time_fields(optional=('observed_at', 'available_at'), order=('observed_at', 'available_at'))                   # the oldest observation used cannot come after the latest availability of a rate used
@dataclass(frozen=True)
class Conversion:
    """One conversion with everything needed to audit it."""

    amount_in: float
    currency_in: str
    amount_out: float
    currency_out: str
    rate: float                      # units of currency_out per unit of currency_in
    at: pd.Timestamp
    observed_at: pd.Timestamp | None     # the OLDEST rate observation used (None for a no-op)
    available_at: pd.Timestamp | None    # the LATEST availability time of a rate used (<= at)
    age_hours: float
    stale: bool
    noop: bool

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        for k in ("at", "observed_at", "available_at"):
            d[k] = None if d[k] is None else str(d[k])
        return d


def _t(x) -> pd.Timestamp:
    return parse_time(x, "timestamp", UnitError)


class FxRateBook:
    """Rates against one base currency, each with the time it describes and the time it became available. Append-only in spirit: ``add`` never overwrites, a later ``available_at`` supersedes."""

    def __init__(self, base: str = "USD"):
        self.base = check_currency(base)
        self._obs: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, float]]] = {}      # ccy -> [(available_at, valid_time, base_per_unit)] sorted by available_at

    def add(self, currency: str, valid_time, base_per_unit: float, available_at=None, naive_clock: str = "refuse") -> None:
        if naive_clock == "refuse":
            refuse_naive_clock_time(valid_time, "valid_time", UnitError)                 # the strict scalar-time gate (legacy: naive_clock='utc')
            refuse_naive_clock_time(available_at, "available_at", UnitError)
        c = check_currency(currency)
        if c == self.base:
            raise UnitError(f"{c} is the base currency: its rate is 1 by definition and is not stored")
        if isinstance(base_per_unit, bool) or not _finite_number(base_per_unit) or base_per_unit <= 0:
            raise UnitError("a rate must be a finite positive number")
        v = _t(valid_time)
        a = v if available_at is None else _t(available_at)
        if a < v:
            raise UnitError(f"{c}: a rate cannot be available ({a}) before the time it describes ({v})")
        rows = self._obs.setdefault(c, [])
        rows.append((a, v, float(base_per_unit)))
        rows.sort(key=lambda r: (r[0], r[1]))

    def quote_pair(self, pair_base: str, pair_quote: str, valid_time, rate: float, available_at=None) -> None:
        """A direct quote of ``pair_base`` in ``pair_quote`` (EURUSD 1.10 = one EUR is 1.10 USD) where one side is this book's base."""
        b, q = check_currency(pair_base), check_currency(pair_quote)
        if q == self.base:
            self.add(b, valid_time, rate, available_at)
        elif b == self.base:
            if not _finite_number(rate) or rate <= 0:
                raise UnitError("a rate must be a finite positive number")
            inv = 1.0 / float(rate)
            if not math.isfinite(inv) or inv <= 0:
                raise UnitError("the inverse of this rate under- or overflows")
            self.add(q, valid_time, inv, available_at)
        else:
            raise UnitError(f"{b}{q} does not involve the base {self.base}: add each currency against the base")

    @classmethod
    def from_fx_table(cls, table) -> "FxRateBook":
        """From an ``ml.alloc_fx.FxTable`` (base units per unit, with an availability time per rate)."""
        book = cls(table.base)
        for ccy in table.currencies():
            r, av = table._rates[ccy], table._avail[ccy]
            for t in r.index:
                book.add(ccy, t, float(r.loc[t]), av.loc[t])
        return book

    def currencies(self) -> list[str]:
        return sorted(self._obs) + [self.base]

    def _usable(self, ccy: str, at: pd.Timestamp):
        rows = [r for r in self._obs.get(ccy, []) if r[0] <= at]
        if not rows:
            return None
        return max(rows, key=lambda r: (r[1], r[0]))           # latest described time among what was public

    @staticmethod
    def _gate_at(at, naive_clock: str) -> None:
        """The strict READ gate: the valuation instant decides which rates were public, so a zone-less clock time is refused (legacy: ``naive_clock='utc'``)."""
        if naive_clock not in ("refuse", "utc"):
            raise UnitError("naive_clock must be 'refuse' or 'utc'")
        if naive_clock == "refuse":
            refuse_naive_clock_time(at, "at", UnitError)

    def base_rate(self, ccy: str, at, policy: StalePolicy, naive_clock: str = "refuse") -> tuple[float, pd.Timestamp | None, pd.Timestamp | None, bool]:
        """``(base_per_unit, observed_at, available_at, stale)`` for ``ccy`` at instant ``at`` under ``policy``."""
        self._gate_at(at, naive_clock)
        c = check_currency(ccy)
        if not isinstance(policy, StalePolicy):
            raise UnitError("a StalePolicy is required: missing and stale rates are never handled implicitly")
        if c == self.base:
            return 1.0, None, None, False
        a = _t(at)
        row = self._usable(c, a)
        if row is None:
            known = self._obs.get(c)
            why = "no rate is known for it" if not known else f"the first rate for it is available from {min(r[0] for r in known)}, after {a}"
            raise FxUnavailable(f"no {c}/{self.base} rate usable at {a}: {why}; a rate is never guessed or taken from the future")
        avail, valid, rate = row
        age = a - valid
        if age > policy.max_age:
            raise FxUnavailable(f"the latest {c}/{self.base} rate at {a} describes {valid} and is {age} old, beyond the maximum {policy.max_age}")
        stale = age > policy.fresh_within
        if stale and policy.mode == "refuse":
            raise FxUnavailable(f"the latest {c}/{self.base} rate at {a} describes {valid} and is {age} old; the policy refuses a rate older than {policy.fresh_within}")
        return rate, valid, avail, stale

    def rate(self, src: str, dst: str, at, policy: StalePolicy, naive_clock: str = "refuse") -> Conversion:
        """The conversion factor from ``src`` to ``dst`` (a unit amount) with its audit trail."""
        return self.convert(Money(1.0, src), dst, at, policy, naive_clock)

    def convert(self, money: Money, dst: str, at, policy: StalePolicy, naive_clock: str = "refuse") -> Conversion:
        self._gate_at(at, naive_clock)
        if not isinstance(money, Money):
            raise UnitError("convert takes Money: a bare number has no currency and may already be converted")
        dst = check_currency(dst)
        a = _t(at)
        if money.currency == dst:
            return Conversion(money.amount, dst, money.amount, dst, 1.0, a, None, None, 0.0, False, True)
        r_src, o1, v1, s1 = self.base_rate(money.currency, a, policy, "utc")
        r_dst, o2, v2, s2 = self.base_rate(dst, a, policy, "utc")
        rate = r_src / r_dst
        out = money.amount * rate
        if not math.isfinite(rate) or rate <= 0 or not math.isfinite(out):
            raise UnitError(f"the {money.currency}->{dst} conversion over/underflows (cross rate {rate!r}, amount {out!r}): refused, not returned as a non-finite number")
        obs = [x for x in (o1, o2) if x is not None]
        avs = [x for x in (v1, v2) if x is not None]
        oldest = min(obs) if obs else None
        return Conversion(money.amount, money.currency, out, dst, rate, a, oldest, max(avs) if avs else None, float((a - oldest) / pd.Timedelta(hours=1)) if oldest is not None else 0.0, bool(s1 or s2), False)

    def to_base(self, money: Money, at, policy: StalePolicy, naive_clock: str = "refuse") -> Conversion:
        return self.convert(money, self.base, at, policy, naive_clock)

    def amount_to_base(self, amount: float, currency: str, at, policy: StalePolicy, naive_clock: str = "refuse") -> Conversion:
        """:meth:`to_base` for callers that hold a number and its currency separately (so they need not import :class:`Money`)."""
        return self.convert(Money(amount, currency), self.base, at, policy, naive_clock)

    def converter(self, at, policy: StalePolicy, naive_clock: str = "refuse"):
        """A ``ledger.currency.CurrencyConverter`` holding this book's rates as usable at ``at`` (currencies without a usable rate are left out, so the ledger raises for them, as it does)."""
        from ..ledger.currency import CurrencyConverter

        self._gate_at(at, naive_clock)

        cc = CurrencyConverter(self.base)
        for c in sorted(self._obs):
            try:
                cc.set_pair(c, self.base, self.base_rate(c, at, policy, "utc")[0])
            except FxUnavailable:
                continue
        return cc


def roundtrip_error(book: FxRateBook, money: Money, via: str, at, policy: StalePolicy, naive_clock: str = "refuse") -> float:
    """Relative error of ``money -> via -> money``: zero up to floating-point rounding because both legs use the same rate book at the same instant."""
    there = book.convert(money, via, at, policy, naive_clock)
    back = book.convert(Money(there.amount_out, via), money.currency, at, policy, naive_clock)
    return abs(back.amount_out - money.amount) / max(abs(money.amount), 1e-300)


# ------------------------------------------------------------------------------------------------------------------------------ valuation
def value_portfolio(positions: list[Position], book: FxRateBook, at, policy: StalePolicy, cash: list[Money] | None = None, tol: float = 1e-9, naive_clock: str = "refuse") -> dict:
    """The portfolio's value in the book's base currency at ``at`` with every conversion, and its reconciliation.

    Two routes must agree to ``tol`` (relative): the sum of each position's converted notional, and the conversion of each currency's subtotal. A position already priced in the base currency is not converted
    (a recorded no-op), so the base value cannot be converted twice."""
    FxRateBook._gate_at(at, naive_clock)                                                              # gate once, before any use (a loop below converts every leg)
    if not positions and not cash:
        raise UnitError("nothing to value")
    parts = []
    legs = [(p.symbol, p.notional()) for p in positions] + [(f"cash:{m.currency}", m) for m in (cash or [])]
    for sym, m in legs:
        cv = book.to_base(m, at, policy, naive_clock)
        parts.append({"symbol": sym, "local_amount": m.amount, "currency": m.currency, "rate_to_base": cv.rate, "base_amount": cv.amount_out, "stale": cv.stale, "noop": cv.noop, "rate_observed_at": None if cv.observed_at is None else str(cv.observed_at),
                      "rate_available_at": None if cv.available_at is None else str(cv.available_at)})
    total = math.fsum(p["base_amount"] for p in parts)
    by_ccy: dict[str, float] = {}
    for sym, m in legs:
        by_ccy[m.currency] = by_ccy.get(m.currency, 0.0) + m.amount
    alt = math.fsum(book.to_base(Money(a, c), at, policy, naive_clock).amount_out for c, a in by_ccy.items())
    scale = max(abs(total), abs(alt), math.fsum(abs(p["base_amount"]) for p in parts), 1e-300)
    diff = abs(total - alt)
    out = {"base_currency": book.base, "at": str(_t(at)), "total": total, "parts": parts, "by_currency_local": by_ccy,
           "reconciliation": {"sum_of_parts": total, "from_currency_subtotals": alt, "abs_difference": diff, "relative_difference": diff / scale, "tolerance": tol, "ok": bool(diff / scale <= tol)},
           "any_stale": any(p["stale"] for p in parts), "policy": {"mode": policy.mode, "fresh_within_hours": policy.fresh_within / pd.Timedelta(hours=1), "max_age_hours": policy.max_age / pd.Timedelta(hours=1)}}
    if not out["reconciliation"]["ok"]:
        raise UnitError(f"valuation does not reconcile: {diff!r} (relative {diff / scale:.3e}) exceeds {tol}")
    return out


@dataclass
class UnitTag:
    """What a number in a contract means: its scale (decimal/percent/bps) and, for money, its currency."""

    scale: str = "decimal"
    currency: str = ""

    def __post_init__(self):
        if self.scale not in SCALES:
            raise UnitError(f"scale must be one of {list(SCALES)}")
        if self.currency:
            check_currency(self.currency)
