"""The point-in-time store: market data as it was KNOWN, not as it later turned out.

Every query takes a decision time ``ts`` and sees only events with ``available_at <= ts``. Among those it returns the latest OBSERVATION (largest ``timestamp``); if that observation
was revised, the ``revision_policy`` decides which version a trader could have seen: ``latest_known`` (the most recently published revision as of ``ts``, the default) or
``first_release`` (the original number, ignoring later corrections: the honest choice for anything that is heavily revised, such as macro data).

The store keeps an audit of what it returned: ``max_available_returned`` must never exceed the query time, and :meth:`assert_no_lookahead` checks that, so a leak (a bug in an adapter
or in the engine's clock) fails loudly instead of flattering a backtest.

Prices of any kind are available through :meth:`price`, which looks across quote, trade, bar, mark and settlement events and reports what it found and how old it is: age is a first-class
output because a stale price is the usual way a mixed-asset backtest goes wrong.
"""

from __future__ import annotations

from src.utils.timefields import time_fields

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contracts import REVISION_POLICIES
from .events import COLUMNS
from src.utils.timeparse import as_datetime64, as_datetime_index, as_timestamp, ns_clamped, parse_duration, parse_time, refuse_naive_clock_time

PRICE_ORDER = ("quote", "trade", "bar", "mark", "settlement")


class Obs:
    """One event row, read lazily from the store's column arrays (attribute access: ``obs.bid``, ``obs.timestamp``, ``obs.curve_values``)."""

    __slots__ = ("_store", "row")

    def __init__(self, store: "PointInTimeStore", row: int):
        self._store, self.row = store, row

    def __getattr__(self, name):
        try:
            return self._store._cols[name][self.row]
        except KeyError:
            raise AttributeError(name) from None

    def get(self, name, default=None):
        v = self._store._cols[name][self.row]
        return default if v is None or (isinstance(v, float) and v != v) else v

    def as_dict(self) -> dict:
        return {c: self._store._cols[c][self.row] for c in COLUMNS}

    def __repr__(self):
        return f"Obs({self.instrument_id} {self.event_type} @{as_timestamp(self.timestamp)} avail {as_timestamp(self.available_at)})"


@time_fields(instants=('timestamp',), optional=('available_at',), durations=('age',))
@dataclass(frozen=True)
class PriceSnapshot:
    instrument_id: str
    source: str                      # the event type the price came from
    timestamp: pd.Timestamp          # observation time
    available_at: pd.Timestamp
    mid: float
    bid: float
    ask: float
    last: float
    volume: float
    age: pd.Timedelta                # decision time minus observation time

    @property
    def spread(self) -> float:
        return self.ask - self.bid if np.isfinite(self.ask) and np.isfinite(self.bid) else float("nan")


class _Group:
    __slots__ = ("avail", "obs", "rows", "best", "has_revisions")

    def __init__(self, avail, obs, rows):
        self.avail, self.obs, self.rows = avail, obs, rows
        order = np.lexsort((np.arange(len(avail)), avail))              # rows arrive sorted by availability; keep that, ties by position
        if not (order == np.arange(len(avail))).all():                  # an explicit refusal, not an assert (which python -O removes)
            raise ValueError("events are not sorted by availability (a missing or out-of-order available_at)")
        best = np.empty(len(avail), dtype=np.int64)
        cur = 0
        for i in range(len(avail)):
            if (obs[i], avail[i]) >= (obs[cur], avail[cur]):
                cur = i
            best[i] = cur
        self.best = best
        self.has_revisions = len(np.unique(obs)) != len(obs)


def _gate_text_clock(t, name: str, naive_clock: str) -> None:
    """The strict read gate for a decision instant given as TEXT: a zone-less clock time string ('2024-01-02 11:00') is refused (``naive_clock='utc'`` is the explicit legacy policy). A Timestamp / datetime
    OBJECT is the engine's own clock (naive UTC by the platform convention) and is unchanged."""
    if naive_clock not in ("refuse", "utc"):
        raise ValueError("naive_clock must be 'refuse' or 'utc'")
    if naive_clock == "refuse" and isinstance(t, str):
        refuse_naive_clock_time(t, name, ValueError)


class PointInTimeStore:
    def __init__(self, events: pd.DataFrame, revision_policy: str = "latest_known", max_age: str | pd.Timedelta | None = None):
        if revision_policy not in REVISION_POLICIES:
            raise ValueError(f"revision_policy must be one of {REVISION_POLICIES}")
        self.revision_policy = revision_policy
        self.max_age = None if max_age is None else parse_duration(max_age, "max_age")
        self.max_available_returned = pd.Timestamp.min
        self.violations = 0
        self.queries = 0
        self._build(events)

    def _build(self, events: pd.DataFrame) -> None:
        df = events
        for col in ("available_at", "timestamp"):
            if df[col].isna().any():
                raise ValueError(f"{col} is missing (NaT) for {int(df[col].isna().sum())} event(s): an event without an availability time cannot be placed in time")
        if self.revision_policy == "first_release":
            df = df.sort_values(["available_at", "timestamp"], kind="stable").drop_duplicates(["instrument_id", "event_type", "timestamp"], keep="first")
        df = df.sort_values(["available_at", "timestamp", "instrument_id", "event_type", "revision"], kind="stable").reset_index(drop=True)
        self.events = df
        self._cols = {c: df[c].to_numpy() for c in COLUMNS}
        avail = as_datetime64(df["available_at"]).astype(np.int64)
        obs = as_datetime64(df["timestamp"]).astype(np.int64)
        self._avail_all = avail
        self._groups: dict[tuple, _Group] = {}
        keys = list(zip(df["instrument_id"].to_numpy(), df["event_type"].to_numpy()))
        positions: dict[tuple, list] = {}
        for i, k in enumerate(keys):
            positions.setdefault(k, []).append(i)
        for k, rows in positions.items():
            rows = np.asarray(rows, dtype=np.int64)
            self._groups[k] = _Group(avail[rows], obs[rows], rows)

    def extend(self, events: pd.DataFrame) -> int:
        """Append newly arrived events (a live or paper-trading feed). Every new row must become available STRICTLY after the last stored one, so the rows already consumed by an engine
        keep their positions; data that arrives late with an older ``available_at`` is rejected, not silently re-ordered. Returns the number of rows added."""
        if events is None or not len(events):
            return 0
        last = int(self._avail_all[-1]) if len(self._avail_all) else None
        first_new = int(as_datetime64(events["available_at"]).astype(np.int64).min())
        if last is not None and first_new <= last:
            last_ts, new_ts = as_timestamp(last, unit="ns"), as_timestamp(first_new, unit="ns")
            raise ValueError(f"extend: new events must be available after {last_ts} (got {new_ts}); late data cannot be inserted behind the clock")
        self._build(pd.concat([self.events, events], ignore_index=True) if len(self.events) else events)
        return len(events)

    # -------------------------------------------------------------------------------------------------------------------------------- basics
    def instruments(self, event_type: str | None = None) -> list[str]:
        return sorted({i for i, e in self._groups if event_type is None or e == event_type})

    def event_types(self, instrument_id: str) -> list[str]:
        return sorted(e for i, e in self._groups if i == instrument_id)

    def has(self, instrument_id: str, event_type: str) -> bool:
        return (instrument_id, event_type) in self._groups

    @property
    def span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return as_timestamp(self.events["available_at"].iloc[0]), as_timestamp(self.events["available_at"].iloc[-1])

    def _note(self, ts: pd.Timestamp, avail_ns: int):
        self.queries += 1
        a = as_timestamp(avail_ns, unit="ns")
        if a > self.max_available_returned:
            self.max_available_returned = a
        if a > ts:
            self.violations += 1

    def assert_no_lookahead(self):
        if self.violations:
            raise AssertionError(f"{self.violations} queries returned data that was not yet available")

    # ----------------------------------------------------------------------------------------------------------------------------- lookups
    def latest(self, instrument_id: str, event_type: str, ts, max_age=None, naive_clock: str = "refuse") -> Obs | None:
        """The latest observation of ``(instrument, type)`` known at ``ts``, or None if there is none or it is older than ``max_age``."""
        _gate_text_clock(ts, "ts", naive_clock)
        ts = parse_time(ts, "ts")                                    # parse BEFORE the lookup: an unknown instrument must not hide a bad time
        age_limit = self.max_age if max_age is None else parse_duration(max_age, "max_age")
        g = self._groups.get((instrument_id, event_type))
        if g is None:
            return None
        k = int(np.searchsorted(g.avail, ns_clamped(ts), side="right"))
        if k == 0:
            return None
        j = int(g.best[k - 1])
        if age_limit is not None and ns_clamped(ts) - int(g.obs[j]) > age_limit.value:
            return None
        self._note(ts, g.avail[j])
        return Obs(self, int(g.rows[j]))

    def history(self, instrument_id: str, event_type: str, field: str, ts, n: int | None = None, since=None, naive_clock: str = "refuse") -> pd.Series:
        """The series of ``field`` over observation times known at ``ts`` (revisions resolved by the policy), last ``n`` points, from ``since`` if given."""
        _gate_text_clock(ts, "ts", naive_clock)
        _gate_text_clock(since, "since", naive_clock)
        ts = parse_time(ts, "ts")                                    # parse BEFORE the lookup
        since_ns = None if since is None else ns_clamped(parse_time(since, "since"))          # a bad `since` is refused whatever the lookup finds
        if n is not None:
            if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
                raise ValueError(f"n must be a positive whole number or None, got {n!r}")
        g = self._groups.get((instrument_id, event_type))
        empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([], dtype="datetime64[ns]"), name=field)
        if g is None:
            return empty
        k = int(np.searchsorted(g.avail, ns_clamped(ts), side="right"))
        if k == 0:
            return empty
        if not g.has_revisions:
            obs, rows, av = g.obs[:k], g.rows[:k], g.avail[:k]
            if n is not None and not len(obs) <= n:
                order = np.argsort(obs, kind="stable")[-n:]
                obs, rows, av = obs[order], rows[order], av[order]
            elif len(obs) > 1 and np.any(np.diff(obs) < 0):
                order = np.argsort(obs, kind="stable")
                obs, rows, av = obs[order], rows[order], av[order]
        else:
            frame = pd.DataFrame({"obs": g.obs[:k], "avail": g.avail[:k], "row": g.rows[:k]}).sort_values(["obs", "avail"], kind="stable").drop_duplicates("obs", keep="last")
            if n is not None:
                frame = frame.tail(n)
            obs, rows, av = frame["obs"].to_numpy(), frame["row"].to_numpy(), frame["avail"].to_numpy()
        if since_ns is not None:
            keep = obs >= since_ns
            obs, rows, av = obs[keep], rows[keep], av[keep]
        if len(av):
            self._note(ts, int(av.max()))
        values = self._cols[field][rows]
        if values.dtype == object:
            return pd.Series(values, index=as_datetime_index(obs.astype("datetime64[ns]")), name=field)
        return pd.Series(values.astype("float64"), index=as_datetime_index(obs.astype("datetime64[ns]")), name=field)

    def wide(self, instrument_ids, event_type: str, field: str, ts, n: int | None = None, naive_clock: str = "refuse") -> pd.DataFrame:
        """A frame of ``field`` histories, one column per instrument, on the union of observation times (no forward fill: gaps stay visible)."""
        _gate_text_clock(ts, "ts", naive_clock)
        cols = {i: self.history(i, event_type, field, ts, n, naive_clock="utc") for i in instrument_ids}
        return pd.DataFrame(cols).sort_index()

    def price(self, instrument_id: str, ts, order=PRICE_ORDER, max_age=None, naive_clock: str = "refuse") -> PriceSnapshot | None:
        """The most recent price information for an instrument across event types: the observation with the latest timestamp, ties broken by ``order``."""
        _gate_text_clock(ts, "ts", naive_clock)
        ts = parse_time(ts, "ts")
        best: tuple | None = None
        for rank, et in enumerate(order):
            o = self.latest(instrument_id, et, ts, max_age, naive_clock="utc")
            if o is None:
                continue
            key = (as_timestamp(o.timestamp).value, -rank)
            if best is None or key > best[0]:
                best = (key, et, o)
        if best is None:
            return None
        _, et, o = best
        bid = ask = last = float("nan")
        if et == "quote":
            bid, ask = float(o.bid), float(o.ask)
            last = float(o.trade) if o.trade == o.trade else (bid + ask) / 2.0
            mid = (bid + ask) / 2.0
        elif et == "trade":
            last = mid = float(o.trade)
        elif et == "bar":
            last = mid = float(o.close)
        elif et == "mark":
            last = mid = float(o.mark_price)
        else:
            last = mid = float(o.settlement)
        vol = float(o.volume) if o.volume == o.volume else float("nan")
        return PriceSnapshot(instrument_id, et, as_timestamp(o.timestamp), as_timestamp(o.available_at), mid, bid, ask, last, vol, ts - as_timestamp(o.timestamp))

    def curve(self, curve_id: str, ts, max_age=None, naive_clock: str = "refuse") -> tuple[pd.Timestamp, dict] | None:
        _gate_text_clock(ts, "ts", naive_clock)
        o = self.latest(curve_id, "curve", ts, max_age, naive_clock="utc")
        return None if o is None else (as_timestamp(o.timestamp), dict(o.curve_values))

    def funding(self, instrument_id: str, ts, naive_clock: str = "refuse") -> Obs | None:
        _gate_text_clock(ts, "ts", naive_clock)
        return self.latest(instrument_id, "funding", ts, naive_clock="utc")

    def fixing(self, index_id: str, date, ts, naive_clock: str = "refuse") -> float | None:
        """The fixing of ``index_id`` observed on ``date`` as known at ``ts`` (None if not yet published)."""
        _gate_text_clock(date, "date", naive_clock)
        _gate_text_clock(ts, "ts", naive_clock)
        d = parse_time(date, "date").normalize()
        h = self.history(index_id, "fixing", "value", ts, naive_clock="utc")
        if h.empty:
            return None
        match = h[h.index.normalize() == d]
        return None if match.empty else float(match.iloc[-1])

    # ------------------------------------------------------------------------------------------------------------------------------ replay
    def slice(self, start=None, end=None, instrument_ids=None, event_types=None, naive_clock: str = "refuse") -> pd.DataFrame:
        """Events with ``start < available_at <= end`` in delivery order."""
        _gate_text_clock(start, "start", naive_clock)
        _gate_text_clock(end, "end", naive_clock)
        a = self._avail_all
        lo = 0 if start is None else int(np.searchsorted(a, ns_clamped(parse_time(start, "start")), side="right"))
        hi = len(a) if end is None else int(np.searchsorted(a, ns_clamped(parse_time(end, "end")), side="right"))
        out = self.events.iloc[lo:hi]
        if instrument_ids is not None:
            out = out[out["instrument_id"].isin(list(instrument_ids))]
        if event_types is not None:
            out = out[out["event_type"].isin(list(event_types))]
        return out
