"""The canonical temporal contract (ADR-0001, OD-01; PHASE_II P24.08.01 / P24.02.02 / P24.05.01 support): ONE record of the time facts of a datum, each kept separate.

A datum can carry up to nine timestamps and one revision label. They answer different questions, and a field called "time" that is sometimes one and sometimes another is the standard source of look-ahead error:

=================  ====================================================================================================================================================
field              meaning
=================  ====================================================================================================================================================
event_time         when the thing happened (a trade, a release date, the instant a quantity was observed)
valid_time         the instant, or the START of the half-open interval ``[valid_time, valid_end)``, that the value describes (a quarter, a month, a fixing date)
valid_end          optional end of the validity interval (exclusive); absent means a point
publication_time   when the SOURCE made the datum public
receipt_time       when THIS platform received the bytes
known_time         when the platform (or the store under test) first knew the datum (the bitemporal ``known_time``)
available_time     when a decision maker could use it; a decision at ``t`` may use a datum iff ``available_time <= t`` (non-strict, as ``research.contracts`` does)
revision_time      when this revision of the value was issued; ``revision_id`` labels it (an integer ordinal or a text label such as ``as_filed``)
ingestion_time     when this platform WROTE the datum to a store
=================  ====================================================================================================================================================

Rules
-----
* NEVER CONFLATED, NEVER DEFAULTED. A field the source does not state is ``None``; no constructor, factory or view fills one field from another. A datum without ``available_time`` is not visible to any
  decision (fail closed), it is never assumed available at its event, publication or receipt time. An adapter that wants such an assumption states it explicitly and records it in ``latency_policy``.
* UTC ONLY. Every timestamp is a timezone-aware UTC ``pd.Timestamp``. :func:`normalise_utc` refuses a naive input (a naive time has no instant: DST gaps and overlaps make wall-clock text ambiguous, and
  reading it as UTC silently shifts it), converts an aware one, and reuses :mod:`src.utils.timeparse` for the guards (numbers, 'now'-like words, texts without a year). The one escape hatch is
  ``naive="utc"``, used by the raw store (which has always read a naive ``retrieved_at`` as UTC; behaviour unchanged) and by the bridge adapters of components whose clocks are naive UTC (engine, bitemporal
  store); every use is documented where it happens.
* ORDERING INVARIANTS (:data:`INVARIANTS`), checked by :meth:`TemporalRecord.violations` / :meth:`TemporalRecord.validate`; a violation is a typed :class:`TemporalError`, never a silent repair. An invariant
  that mentions a field the record does not carry is not checked (absent is absent). The STRICT profile is the whole table; ``RAWSTORE`` is the subset the raw store has always enforced, with its own wording.

  ===========================  =================================================================================================================================================
  id                           rule and reason
  ===========================  =================================================================================================================================================
  event_le_publication         ``event_time <= publication_time``: a datum cannot be published before the event it describes (a scheduled release of an EXPECTED value is another record type)
  publication_le_receipt       ``publication_time <= receipt_time``: a response cannot be received before it was published
  publication_le_available     ``publication_time <= available_time``: nobody can use a datum before it is public
  receipt_le_known             ``receipt_time <= known_time``: the platform cannot know a datum before it received it
  receipt_le_ingestion         ``receipt_time <= ingestion_time``: the platform cannot write a response before it received it
  known_le_available           ``known_time <= available_time``, ONLY when ``latency_policy`` is declared (the policy that relates knowledge to usability is an assumption and must be named)
  publication_le_revision      ``publication_time <= revision_time``: the first revision cannot predate publication
  valid_interval               ``valid_time < valid_end`` and ``valid_end`` requires ``valid_time`` (an interval is non-empty and has a start)
  ===========================  =================================================================================================================================================

* A visible datum: :func:`as_of` returns, per key, the record with the greatest ``(available_time, revision_time, input position)`` among those with ``available_time <= t``. A later vintage therefore never
  changes what an earlier ``t`` returns, and a delayed publication is invisible between its event and its availability.
* REPLAY: :func:`replay_views` feeds records in receipt order and maintains the view incrementally (a streaming maximum with a pending queue, a different algorithm from the batch filter in
  :func:`as_of`); at every step it equals the batch view over the received prefix. Under the STRICT profile with a declared latency policy, ``receipt_time <= known_time <= available_time``, so a record
  received after ``t`` is not available at ``t`` and the view over ALL records equals the view over the prefix (:func:`as_of` and :func:`replay_views` agree; tests pin this).

What this module does not do: it is a pure-data contract. It does not read a store, it does not know the engine or the research layer (OD-24: layer-2 package; the adapters live in
``src/research/temporal_bridge.py``), and it makes no claim about any provider's real timestamps. Open assumptions (ADR-0001): strictness of ``event_le_publication`` for forward-dated releases, and the
meaning of ``known_time`` for the raw store, whose ``known_time`` is source-side knowability and not platform knowledge (see ``docs/temporal_contract.md``).
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any

import pandas as pd

from ..utils.timeparse import as_timestamp, parse_time

TIME_FIELDS = ("event_time", "valid_time", "valid_end", "publication_time", "receipt_time", "known_time", "available_time", "revision_time", "ingestion_time")


class TemporalError(ValueError):
    """A temporal fact the contract refuses (naive time, impossible order, missing availability)."""


# ------------------------------------------------------------------------------------------------------------------ normaliser
def normalise_utc(x, name: str = "timestamp", error: type[Exception] = TemporalError, naive: str = "refuse") -> pd.Timestamp:
    """One instant as a timezone-aware UTC ``pd.Timestamp``. ``naive="refuse"`` (default): a timestamp without a zone is refused. ``naive="utc"``: it is read as UTC (documented legacy path of the raw store and of
    components with naive-UTC clocks). Numbers, booleans, 'now'-like words, texts without a year and missing values are refused by :func:`src.utils.timeparse.parse_time` with ``error``."""
    if naive not in ("refuse", "utc"):
        raise ValueError("naive is 'refuse' or 'utc'")
    base = parse_time(x, name, error)                                       # guards + UTC instant (naive form); every refusal comes from the one parser
    if naive == "refuse":
        probe = x if not isinstance(x, str) else str(x)
        if as_timestamp(probe, name=name, error=error).tzinfo is None:
            raise error(f"{name} has no timezone: a naive time is not an instant (give an offset or 'Z'); got {x!r}")
    return base.tz_localize("UTC")


def iso_ms(t: pd.Timestamp) -> str:
    """The stored text form of an instant (millisecond, 'Z'); the raw store's format since the first fetch record."""
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ------------------------------------------------------------------------------------------------------------------ invariants
@dataclass(frozen=True)
class Invariant:
    id: str
    earlier: str
    later: str
    reason: str
    needs_latency_policy: bool = False


INVARIANTS: dict[str, Invariant] = {i.id: i for i in (
    Invariant("event_le_publication", "event_time", "publication_time", "a datum cannot be published before the event it describes"),
    Invariant("publication_le_receipt", "publication_time", "receipt_time", "a response cannot be received before it was published"),
    Invariant("publication_le_available", "publication_time", "available_time", "a datum cannot be available before it is public"),
    Invariant("receipt_le_known", "receipt_time", "known_time", "the platform cannot know a datum before it received it"),
    Invariant("receipt_le_ingestion", "receipt_time", "ingestion_time", "the platform cannot write a response before it received it"),
    Invariant("known_le_available", "known_time", "available_time", "knowledge precedes use under the declared latency policy", needs_latency_policy=True),
    Invariant("publication_le_revision", "publication_time", "revision_time", "the first revision cannot predate publication"),
)}


@dataclass(frozen=True)
class Profile:
    """The invariants a caller enforces (in order), their names for the caller's own vocabulary, and optional exact messages."""
    name: str
    invariants: tuple[str, ...]
    labels: Mapping[str, str] = field(default_factory=dict)
    messages: Mapping[str, str] = field(default_factory=dict)
    interval: bool = True


STRICT = Profile("strict", tuple(INVARIANTS))
RAWSTORE = Profile(                                                               # the raw store's three order checks, with the wording it has always used (behaviour unchanged)
    "rawstore", ("publication_le_receipt", "publication_le_available", "receipt_le_ingestion"),
    labels={"receipt_time": "retrieved_at", "available_time": "available_at"},
    messages={"publication_le_receipt": "retrieved_at is before publication_time: a response cannot be received before it was published",
              "publication_le_available": "available_at is before publication_time",
              "receipt_le_ingestion": "ingestion_time is before retrieved_at: the platform cannot write a response before it received it"},
    interval=False)


# ------------------------------------------------------------------------------------------------------------------ the record
@dataclass(frozen=True)
class TemporalRecord:
    """The time facts of ONE datum. Construction normalises each given timestamp to aware UTC (a naive one is refused) and checks the types; it does not check orderings: call :meth:`validate` (or build with
    :meth:`checked`). A field not given stays ``None``; nothing is filled from another field."""
    event_time: pd.Timestamp | None = None
    valid_time: pd.Timestamp | None = None
    valid_end: pd.Timestamp | None = None
    publication_time: pd.Timestamp | None = None
    receipt_time: pd.Timestamp | None = None
    known_time: pd.Timestamp | None = None
    available_time: pd.Timestamp | None = None
    revision_time: pd.Timestamp | None = None
    ingestion_time: pd.Timestamp | None = None
    revision_id: int | str | None = None
    latency_policy: str | None = None

    def __post_init__(self):
        for name in TIME_FIELDS:
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, normalise_utc(v, name))
        if self.revision_id is not None and (isinstance(self.revision_id, bool) or not isinstance(self.revision_id, (int, str))):
            raise TemporalError("revision_id is an integer or a label")
        if self.latency_policy is not None and (not isinstance(self.latency_policy, str) or not self.latency_policy.strip()):
            raise TemporalError("latency_policy is a non-empty description of the assumption that relates known_time to available_time")

    # -- checks
    def violations(self, profile: Profile = STRICT) -> list[str]:
        """Every broken invariant of ``profile``, in the profile's order, as the message the caller would see."""
        out = []
        for iid in profile.invariants:
            inv = INVARIANTS[iid]
            if inv.needs_latency_policy and self.latency_policy is None:
                continue
            a, b = getattr(self, inv.earlier), getattr(self, inv.later)
            if a is not None and b is not None and b < a:
                la, lb = profile.labels.get(inv.earlier, inv.earlier), profile.labels.get(inv.later, inv.later)
                out.append(profile.messages.get(iid, f"{lb} is before {la}: {inv.reason}"))
        if profile.interval:
            if self.valid_end is not None and self.valid_time is None:
                out.append("valid_end without valid_time: an interval has a start")
            elif self.valid_end is not None and not self.valid_time < self.valid_end:
                out.append("valid_end is not after valid_time: the validity interval [valid_time, valid_end) must be non-empty")
        return out

    def validate(self, profile: Profile = STRICT, error: type[Exception] = TemporalError) -> TemporalRecord:
        """Raise ``error`` with the first violation, else return ``self``."""
        v = self.violations(profile)
        if v:
            raise error(v[0])
        return self

    @classmethod
    def checked(cls, *, profile: Profile = STRICT, error: type[Exception] = TemporalError, **facts) -> TemporalRecord:
        return cls(**facts).validate(profile, error)

    # -- views
    def visible_at(self, t) -> bool:
        """May a decision at ``t`` use this datum? ``available_time <= t``; a datum without ``available_time`` is never visible (fail closed). ``t`` must be timezone-aware."""
        t = normalise_utc(t, "decision time")
        return self.available_time is not None and self.available_time <= t

    def carried(self) -> tuple[str, ...]:
        """Names of the fields this record states (the others are absent, not zero)."""
        return tuple(f.name for f in fields(self) if getattr(self, f.name) is not None)

    def as_dict(self) -> dict:
        return {f.name: (getattr(self, f.name).isoformat() if f.name in TIME_FIELDS and getattr(self, f.name) is not None else getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any], naive: str = "refuse") -> TemporalRecord:
        """Inverse of :meth:`as_dict`; unknown keys are refused (a typo must not become an absent field)."""
        unknown = set(m) - {f.name for f in fields(cls)}
        if unknown:
            raise TemporalError(f"unknown temporal field(s) {sorted(unknown)}")
        kw = {k: (normalise_utc(v, k, naive=naive) if k in TIME_FIELDS and v is not None else v) for k, v in m.items()}
        return cls(**kw)

    def replace(self, **changes) -> TemporalRecord:
        return replace(self, **changes)


# ------------------------------------------------------------------------------------------------------------------ as-of view and replay
def _default_key(rec: TemporalRecord):
    return rec.valid_time if rec.valid_time is not None else rec.event_time


def _rank(rec: TemporalRecord, position: int) -> tuple:
    return (rec.available_time, rec.revision_time if rec.revision_time is not None else pd.Timestamp.min.tz_localize("UTC"), position)


def _checked(records: Iterable[TemporalRecord], profile: Profile) -> list[TemporalRecord]:
    out = []
    for i, r in enumerate(records):
        if not isinstance(r, TemporalRecord):
            raise TemporalError(f"record {i} is not a TemporalRecord")
        r.validate(profile)
        out.append(r)
    return out


def as_of(records: Iterable[TemporalRecord], t, key: Callable[[TemporalRecord], Any] = _default_key, profile: Profile = STRICT) -> dict:
    """The view a decision at ``t`` has: ``{key: record}``, per key the record with the greatest ``(available_time, revision_time, position)`` among those with ``available_time <= t``. Records that violate
    ``profile`` are refused (not skipped); records without ``available_time`` are not visible; the key must exist (a record whose key is ``None`` is refused: nothing says what it is a value OF)."""
    t = normalise_utc(t, "decision time")
    view: dict = {}
    best: dict = {}
    for i, r in enumerate(_checked(records, profile)):
        if r.available_time is None or r.available_time > t:
            continue
        k = key(r)
        if k is None:
            raise TemporalError("a visible record has no key (valid_time/event_time absent): it cannot be placed in a view")
        rank = _rank(r, i)
        if k not in best or rank > best[k]:
            best[k], view[k] = rank, r
    return view


def receipt_order(records: Iterable[TemporalRecord]) -> list[tuple[int, TemporalRecord]]:
    """``(original position, record)`` in receipt order (ties by position). Every record must state ``receipt_time``: a replay of the platform's own history needs it."""
    recs = list(records)
    for i, r in enumerate(recs):
        if r.receipt_time is None:
            raise TemporalError(f"record {i} has no receipt_time: it cannot be placed in the platform's receipt order")
    return sorted(enumerate(recs), key=lambda p: (p[1].receipt_time, p[0]))


def replay_views(records: Iterable[TemporalRecord], key: Callable[[TemporalRecord], Any] = _default_key, profile: Profile = STRICT) -> Iterator[tuple[pd.Timestamp, TemporalRecord, dict]]:
    """Yield ``(t, record, view)`` for each record in receipt order, ``t`` = its ``receipt_time`` and ``view`` = what a decision at ``t`` sees given only the records received so far. Incremental: a pending
    heap by availability and a running maximum per key. The original position breaks ties exactly as :func:`as_of` does."""
    pending: list = []
    current: dict = {}
    ranks: dict = {}
    for pos, r in receipt_order(_checked(records, profile)):
        if r.available_time is not None:
            heapq.heappush(pending, (r.available_time, pos, r))
        t = r.receipt_time
        while pending and pending[0][0] <= t:
            _, p, rec = heapq.heappop(pending)
            k = key(rec)
            if k is None:
                raise TemporalError("a visible record has no key (valid_time/event_time absent): it cannot be placed in a view")
            rank = _rank(rec, p)
            if k not in ranks or rank > ranks[k]:
                ranks[k], current[k] = rank, rec
        yield t, r, dict(current)


def check_revision_chain(chain: Sequence[TemporalRecord]) -> None:
    """``chain`` lists the successive revisions of ONE value in issue order. Their ``revision_time`` and ``available_time`` must not decrease (a later revision that becomes available earlier than its
    predecessor would make the superseded value look current) and ``revision_id`` must be present and distinct. Raises :class:`TemporalError`."""
    seen = set()
    for i, r in enumerate(chain):
        if r.revision_id is None:
            raise TemporalError(f"revision {i} has no revision_id")
        if r.revision_id in seen:
            raise TemporalError(f"revision_id {r.revision_id!r} repeats")
        seen.add(r.revision_id)
        if i:
            p = chain[i - 1]
            for f in ("revision_time", "available_time"):
                a, b = getattr(p, f), getattr(r, f)
                if a is not None and b is not None and b < a:
                    raise TemporalError(f"revision {i} has {f} before its predecessor: revisions must not move back in time")


__all__ = ["TIME_FIELDS", "INVARIANTS", "STRICT", "RAWSTORE", "Invariant", "Profile", "TemporalError", "TemporalRecord", "normalise_utc", "iso_ms", "as_of", "receipt_order", "replay_views", "check_revision_chain"]
