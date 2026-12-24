"""Temporal contract, schema version 2 (ADR-0001 status update; owner directive Part B items 4-10; PHASE_II P24.08.01, P24.11.01 support).

Additive. ``temporal.py`` (schema version 1) is NOT changed and stays importable; every stored v1 record stays readable through :func:`read_record` / :func:`from_v1`; nothing here rewrites stored data.

What v2 changes, and why
------------------------
* The ambiguous v1 ``known_time`` is SPLIT. v1 used one name for two meanings: the raw store's source-side knowability ("a user of the source could know it") and the platform's availability to a decision maker
  (what the bitemporal adapters assume). v2 has ``source_known_at`` (source side) and ``available_at`` (platform; the only field a decision test uses). The reader refuses to guess which one an old ``known_time`` was:
  the caller states ``known_time_as``.
* Field names say whose clock they are on: ``source_published_at`` (v1 ``publication_time``), ``received_at`` (v1 ``receipt_time``), ``ingested_at`` (v1 ``ingestion_time``); ``decision_time`` is new
  (the instant a decision used the datum).
* No timestamp is required. A missing field stays missing; or it is carried as an ``Estimate`` (field, method label, basis, note) and is then reported as ``estimated``, never ``observed``. ``received_at`` and
  ``ingested_at`` are facts about THIS platform's own past: they can be observed or absent, never estimated (a receipt time is never fabricated).
* Two record types. :class:`TemporalRecordV2` is an OBSERVED HISTORICAL event and carries the ordering invariants (event <= published <= ...). :class:`ScheduledRecord` is a scheduled announcement, a forecast or
  future-effective information: it describes something that has NOT happened (or takes effect later), so the observed-event ordering does not apply and its own constraints do (e.g. ``effective_time`` may be after
  publication). It has no ``event_time`` field: a realised event is a different (observed) record.
* Strict research boundaries REJECT a naive timestamp (:func:`to_utc_ns`). A legacy provider whose clock is a local wall clock states a :class:`TimezonePolicy` (name, IANA zone, DST rule); an ambiguous
  (fold) or non-existent (gap) local time is rejected unless the policy gives a disambiguation. There is no silent UTC. Accepted instants are canonicalised to UTC nanoseconds; an instant outside the
  nanosecond range of pandas (years 1677-2262) is refused, never wrapped.

Layer 2: imports ``utils.timeparse``, numpy-free pandas and the standard library only. No clock, no network, no store access.
"""

from __future__ import annotations

import re
import zoneinfo
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

import pandas as pd

from ..utils.timeparse import as_timestamp
from .temporal import TemporalError, TemporalRecord

SCHEMA_VERSION = 2
OBSERVED, SCHEDULED = "observed_historical", "scheduled"
RECORD_TYPES = (OBSERVED, SCHEDULED)

TIME_FIELDS_V2 = ("event_time", "valid_time", "valid_end", "source_published_at", "source_known_at", "received_at", "ingested_at", "available_at", "revision_time", "decision_time")
NEVER_ESTIMATED = ("received_at", "ingested_at")               # facts about this platform's own past: observed or absent
V1_RENAMES = {"publication_time": "source_published_at", "receipt_time": "received_at", "ingestion_time": "ingested_at", "event_time": "event_time", "valid_time": "valid_time", "valid_end": "valid_end",
              "available_time": "available_at", "revision_time": "revision_time"}                       # v1 known_time is deliberately absent: it is split by the caller's statement
KNOWN_TIME_MEANINGS = ("source_known_at", "available_at")


# ------------------------------------------------------------------------------------------------------------------ time zones and naive input
@dataclass(frozen=True)
class TimezonePolicy:
    """How a LEGACY provider's naive wall-clock times are read. ``zone`` is an IANA name (never an abbreviation, never a fixed offset text: those cannot say what a local time means across a DST change).

    ``ambiguous`` (a local time that occurs twice at a DST fold): ``reject`` (default), ``earlier`` (the first, DST occurrence) or ``later``. ``nonexistent`` (a local time skipped at a DST gap):
    ``reject`` (default), ``shift_forward`` (to the first valid instant after the gap) or ``shift_backward``. The default of both is refusal: a disambiguation is a stated, auditable choice."""
    name: str
    zone: str
    ambiguous: str = "reject"
    nonexistent: str = "reject"

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,79}", self.name):
            raise TemporalError("a timezone policy has a name (letters, digits and . _ : -)")
        if not isinstance(self.zone, str) or "/" not in self.zone and self.zone != "UTC":
            raise TemporalError(f"timezone policy {self.name}: zone must be an IANA name such as 'America/New_York' (got {self.zone!r}); abbreviations such as EST are not zones")
        try:
            zoneinfo.ZoneInfo(self.zone)
        except Exception as exc:                                                       # noqa: BLE001  (ZoneInfoNotFoundError, ValueError for malformed keys)
            raise TemporalError(f"timezone policy {self.name}: unknown IANA zone {self.zone!r}") from exc
        if self.ambiguous not in ("reject", "earlier", "later"):
            raise TemporalError("ambiguous is 'reject', 'earlier' or 'later'")
        if self.nonexistent not in ("reject", "shift_forward", "shift_backward"):
            raise TemporalError("nonexistent is 'reject', 'shift_forward' or 'shift_backward'")

    def as_dict(self) -> dict:
        return {"name": self.name, "zone": self.zone, "ambiguous": self.ambiguous, "nonexistent": self.nonexistent}


def _gap_end_seconds(naive: pd.Timestamp, zone: str) -> int:
    """The UTC second at which the DST gap containing the non-existent local time ``naive`` ENDS (the first valid instant after the gap), for every zone including a whole skipped day (Pacific/Apia, 2011-12-30).
    Transitions are at whole seconds, so a binary search on whole seconds over the wall-clock function ``wall(s) = s + utcoffset(s)`` is exact; the result does not depend on the resolution of ``naive``."""
    zi = zoneinfo.ZoneInfo(zone)
    w_ns = naive.as_unit("ns").value

    def over(sec: int) -> bool:
        off = int(pd.Timestamp(sec, unit="s", tz="UTC").tz_convert(zi).utcoffset().total_seconds())
        return (sec + off) * 1_000_000_000 > w_ns

    centre = w_ns // 1_000_000_000
    lo, hi = centre - 5 * 86400, centre + 5 * 86400
    if over(lo) or not over(hi):
        raise ValueError("no transition found around the local time")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if over(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _localise(naive: pd.Timestamp, policy: TimezonePolicy, name: str, error: type[Exception]) -> pd.Timestamp:
    """Naive wall-clock time -> aware instant under the policy. ONE rule per choice, independent of the input resolution: ``earlier``/``later`` pick the first/second occurrence of a repeated local time;
    ``shift_forward`` = the first valid instant AFTER the gap (the UTC second the gap ends); ``shift_backward`` = ONE NANOSECOND BEFORE that instant (the last representable instant before the gap)."""
    amb = {"reject": "raise", "earlier": True, "later": False}[policy.ambiguous]
    try:
        return naive.tz_localize(policy.zone, ambiguous=amb, nonexistent="raise")
    except Exception as exc:                                                           # noqa: BLE001  (pandas AmbiguousTimeError / NonExistentTimeError / OutOfBounds, all ValueError subclasses)
        kind = type(exc).__name__
        text = str(exc).lower()
        if "Ambiguous" in kind or "ambiguous" in text or "fold" in text:
            raise error(f"{name}: {naive} is ambiguous in {policy.zone} (a DST fold: it occurs twice); policy {policy.name!r} does not disambiguate it") from None
        if "NonExistent" in kind or "nonexistent" in text:
            if policy.nonexistent == "reject":
                raise error(f"{name}: {naive} does not exist in {policy.zone} (a DST gap); policy {policy.name!r} does not shift it") from None
            try:
                end = pd.Timestamp(_gap_end_seconds(naive, policy.zone), unit="s", tz="UTC")
            except (ValueError, OverflowError, OSError):
                raise error(f"{name}: {naive} does not exist in {policy.zone} and the end of the gap cannot be determined") from None
            return end if policy.nonexistent == "shift_forward" else end - pd.Timedelta(1, "ns")
        raise error(f"{name}: {naive} cannot be placed in {policy.zone}: {exc}") from None


def to_utc_ns(x: Any, name: str = "timestamp", *, policy: TimezonePolicy | None = None, error: type[Exception] = TemporalError) -> pd.Timestamp:
    """One instant as a timezone-aware UTC ``pd.Timestamp`` of nanosecond resolution.

    Aware input (an offset, ``Z``, a zone) is converted. NAIVE input is refused with a clear error unless ``policy`` is given, in which case it is read as local time in ``policy.zone`` under the policy's
    fold/gap rules. Numbers, booleans, 'now'-like words, texts without a year, missing values (None, NaT, '') and instants outside the nanosecond range are refused with ``error``."""
    if policy is not None and not isinstance(policy, TimezonePolicy):
        raise error(f"{name}: policy must be a TimezonePolicy")
    if x is None:
        raise error(f"{name} is missing")
    try:
        t = as_timestamp(x, name=name, error=error, required=True)
    except error:
        raise
    except ValueError as exc:                                                         # pandas: unparseable text, out-of-range instants (OutOfBoundsDatetime)
        raise error(f"{name} is not a usable instant: {exc}") from None
    if pd.isna(t):
        raise error(f"{name} is missing")
    if t.tzinfo is None:
        if policy is None:
            raise error(f"{name} has no timezone: a naive time is not an instant (give an offset or 'Z', or have the provider declare a TimezonePolicy); got {x!r}")
        t = _localise(t, policy, name, error)
    try:
        return t.tz_convert("UTC").as_unit("ns")
    except (ValueError, OverflowError) as exc:                                         # an aware instant outside 1677-09-21..2262-04-11 (pandas OutOfBoundsDatetime is a ValueError)
        raise error(f"{name} is outside the nanosecond range (1677-09-21 .. 2262-04-11): {exc}") from None


def instant_key(t: Any, name: str = "timestamp") -> str:
    """The canonical text of an instant, ``YYYY-MM-DDTHH:MM:SS.nnnnnnnnnZ`` (nanoseconds, UTC). Injective on instants: two distinct instants never share a key, an aware and a naive time are never both
    accepted (a naive one is refused), and the key does not depend on the pandas storage unit."""
    u = to_utc_ns(t, name)
    return u.strftime("%Y-%m-%dT%H:%M:%S") + f".{u.microsecond:06d}{u.nanosecond:03d}Z"


# ------------------------------------------------------------------------------------------------------------------ estimates
@dataclass(frozen=True)
class Estimate:
    """A timestamp that is ESTIMATED, not observed: the field, the method that produced it (a label, e.g. ``latency_policy:macro_release_v1``), the fields it was derived from and a note."""
    field: str
    method: str
    basis: tuple = ()
    note: str = ""

    def __post_init__(self):
        if self.field not in TIME_FIELDS_V2:
            raise TemporalError(f"an estimate names one of {TIME_FIELDS_V2} (got {self.field!r})")
        if self.field in NEVER_ESTIMATED:
            raise TemporalError(f"{self.field} is a fact about this platform's own past and is never estimated: a receipt or ingestion time is observed or absent (never fabricated)")
        if not isinstance(self.method, str) or not self.method.strip():
            raise TemporalError("an estimate names its estimation method")
        basis = tuple(self.basis)
        for b in basis:
            if b not in TIME_FIELDS_V2 or b == self.field:
                raise TemporalError(f"estimate of {self.field}: basis field {b!r} is not another temporal field")
        object.__setattr__(self, "basis", basis)

    def as_dict(self) -> dict:
        return {"field": self.field, "method": self.method, "basis": list(self.basis), "note": self.note}


def _estimates(items: Iterable) -> tuple:
    out, seen = [], set()
    for e in items:
        e = e if isinstance(e, Estimate) else Estimate(**dict(e))
        if e.field in seen:
            raise TemporalError(f"{e.field} is estimated twice")
        seen.add(e.field)
        out.append(e)
    return tuple(sorted(out, key=lambda e: e.field))


# ------------------------------------------------------------------------------------------------------------------ invariants (OBSERVED historical events only)
@dataclass(frozen=True)
class Invariant2:
    id: str
    earlier: str
    later: str
    reason: str


INVARIANTS_V2: dict[str, Invariant2] = {i.id: i for i in (
    Invariant2("event_le_source_known", "event_time", "source_known_at", "the source cannot know an event before it happened"),
    Invariant2("event_le_published", "event_time", "source_published_at", "an observed datum cannot be published before the event it describes"),
    Invariant2("source_known_le_available", "source_known_at", "available_at", "nobody can use a datum before the source knew it"),
    Invariant2("published_le_available", "source_published_at", "available_at", "nobody can use a datum before it is public"),
    Invariant2("published_le_received", "source_published_at", "received_at", "a response cannot be received before it was published"),
    Invariant2("source_known_le_received", "source_known_at", "received_at", "the platform cannot receive a datum before the source knew it"),
    Invariant2("received_le_ingested", "received_at", "ingested_at", "the platform cannot write a response before it received it"),
    Invariant2("published_le_revision", "source_published_at", "revision_time", "the first revision cannot predate publication"),
    Invariant2("available_le_decision", "available_at", "decision_time", "a decision cannot use a datum before it was available"),
)}


@dataclass(frozen=True)
class TemporalRecordV2:
    """The time facts of ONE OBSERVED historical datum. Every timestamp is optional; each given one is canonicalised to aware UTC nanoseconds (a naive one is refused, unless ``tz_policy`` was used by the
    caller of :meth:`from_mapping`/:func:`to_utc_ns` BEFORE construction: this class never reads a naive time). Construction checks types and the estimate rules; :meth:`validate` checks the orderings."""
    event_time: pd.Timestamp | None = None
    valid_time: pd.Timestamp | None = None
    valid_end: pd.Timestamp | None = None
    source_published_at: pd.Timestamp | None = None
    source_known_at: pd.Timestamp | None = None
    received_at: pd.Timestamp | None = None
    ingested_at: pd.Timestamp | None = None
    available_at: pd.Timestamp | None = None
    revision_time: pd.Timestamp | None = None
    decision_time: pd.Timestamp | None = None
    revision_id: int | str | None = None
    estimates: tuple = ()
    latency_policy: Any = None                                      # a latency.LatencyPolicy (structured); a bare string is refused here, adapt it with latency.adapt_legacy_text first

    record_type = OBSERVED

    def __post_init__(self):
        for name in TIME_FIELDS_V2:
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, to_utc_ns(v, name))
        if self.revision_id is not None and (isinstance(self.revision_id, bool) or not isinstance(self.revision_id, (int, str))):
            raise TemporalError("revision_id is an integer or a label")
        ests = _estimates(self.estimates)
        object.__setattr__(self, "estimates", ests)
        for e in ests:
            if getattr(self, e.field) is None:
                raise TemporalError(f"{e.field} is marked estimated but carries no value: an absent field stays absent")
        if self.latency_policy is not None:
            if isinstance(self.latency_policy, str):
                raise TemporalError("latency_policy is a structured LatencyPolicy; adapt a legacy text with latency.adapt_legacy_text (it is then marked legacy_unstructured)")
            if not hasattr(self.latency_policy, "basis") or not hasattr(self.latency_policy, "policy_id"):
                raise TemporalError("latency_policy must be a latency.LatencyPolicy")
            if self.available_at is not None and self.latency_policy.basis == "assumed" and not self.is_estimated("available_at"):
                raise TemporalError("available_at comes from an ASSUMED latency policy, so it must be carried as an Estimate (an assumed availability is never labelled observed)")

    # -- status of a field
    def is_estimated(self, name: str) -> bool:
        return any(e.field == name for e in self.estimates)

    def status(self, name: str) -> str:
        """``observed`` (present, not estimated), ``estimated`` (present with an Estimate) or ``missing``."""
        if name not in TIME_FIELDS_V2:
            raise TemporalError(f"{name!r} is not a temporal field")
        if getattr(self, name) is None:
            return "missing"
        return "estimated" if self.is_estimated(name) else "observed"

    def carried(self) -> tuple:
        return tuple(n for n in TIME_FIELDS_V2 if getattr(self, n) is not None)

    # -- checks
    def violations(self) -> list:
        out = []
        for inv in INVARIANTS_V2.values():
            a, b = getattr(self, inv.earlier), getattr(self, inv.later)
            if a is not None and b is not None and b < a:
                out.append(f"{inv.later} is before {inv.earlier}: {inv.reason}")
        if self.valid_end is not None and self.valid_time is None:
            out.append("valid_end without valid_time: an interval has a start")
        elif self.valid_end is not None and not self.valid_time < self.valid_end:
            out.append("valid_end is not after valid_time: the validity interval [valid_time, valid_end) must be non-empty")
        return out

    def validate(self) -> TemporalRecordV2:
        v = self.violations()
        if v:
            raise TemporalError(v[0])
        return self

    def visible_at(self, t) -> bool:
        """A decision at ``t`` may use the datum iff ``available_at <= t``. A datum without ``available_at`` is never visible (fail closed); an ESTIMATED availability is visible but the caller can read
        :meth:`status` to label the use."""
        return self.available_at is not None and self.available_at <= to_utc_ns(t, "decision time")

    # -- serialisation
    def as_dict(self) -> dict:
        d: dict = {"schema_version": SCHEMA_VERSION, "record_type": OBSERVED}
        for n in TIME_FIELDS_V2:
            v = getattr(self, n)
            d[n] = None if v is None else instant_key(v)
        d["revision_id"] = self.revision_id
        d["estimates"] = [e.as_dict() for e in self.estimates]
        d["latency_policy"] = None if self.latency_policy is None else self.latency_policy.as_dict()
        return d

    def replace(self, **changes) -> TemporalRecordV2:
        import dataclasses
        return dataclasses.replace(self, **changes)

    @classmethod
    def from_mapping(cls, m: Mapping, *, tz_policy: TimezonePolicy | None = None) -> TemporalRecordV2:
        """Inverse of :meth:`as_dict` for a VERSION-2 mapping (use :func:`read_record` when the version is not known). Unknown keys are refused. ``tz_policy`` is the legacy provider's declared zone policy,
        used for naive texts only; without one a naive text is refused."""
        m = dict(m)
        ver, typ = m.pop("schema_version", SCHEMA_VERSION), m.pop("record_type", OBSERVED)
        if ver != SCHEMA_VERSION or typ != OBSERVED:
            raise TemporalError(f"not a version-{SCHEMA_VERSION} {OBSERVED} record (schema_version={ver!r}, record_type={typ!r}); use read_record")
        unknown = set(m) - {f.name for f in fields(cls)}
        if unknown:
            raise TemporalError(f"unknown temporal field(s) {sorted(unknown)}")
        kw: dict = {}
        for k, v in m.items():
            if k in TIME_FIELDS_V2:
                kw[k] = None if v is None else to_utc_ns(v, k, policy=tz_policy)
            elif k == "estimates":
                kw[k] = _estimates(v or ())
            elif k == "latency_policy":
                kw[k] = None if v is None else _policy_from(v)
            else:
                kw[k] = v
        return cls(**kw)


def _policy_from(v):
    from .latency import LatencyPolicy
    return v if isinstance(v, LatencyPolicy) else LatencyPolicy.from_mapping(v)


# ------------------------------------------------------------------------------------------------------------------ scheduled / forward-looking information
SCHEDULED_KINDS = ("scheduled_announcement", "forecast", "future_effective")


@dataclass(frozen=True)
class ScheduledRecord:
    """Information about something that has NOT happened yet, or takes effect later: a scheduled release (``scheduled_for``), a forecast (``target_time``), future-effective information such as a rule
    change or a corporate action with an ex-date (``effective_time``). It has no ``event_time``: it is never an observation. Constraints (``kind`` decides which fields are required):

    * ``scheduled_announcement``: ``announced_at`` and ``scheduled_for``, ``scheduled_for >= announced_at`` (a schedule looks forward);
    * ``forecast``: ``announced_at`` (when it was made public) and ``target_time``, ``target_time > announced_at``;
    * ``future_effective``: ``announced_at`` and ``effective_time``; ``effective_time`` MAY be after or before publication (a retroactive correction is legal) and the datum is *in force* at ``t`` only if it is
      also available (:meth:`in_force_at`);
    * all kinds: ``announced_at <= available_at``, ``received_at <= ingested_at``, ``announced_at <= received_at``; a missing field stays missing; estimates as for :class:`TemporalRecordV2`."""
    kind: str
    announced_at: pd.Timestamp | None = None
    available_at: pd.Timestamp | None = None
    received_at: pd.Timestamp | None = None
    ingested_at: pd.Timestamp | None = None
    scheduled_for: pd.Timestamp | None = None
    target_time: pd.Timestamp | None = None
    effective_time: pd.Timestamp | None = None
    revision_time: pd.Timestamp | None = None
    revision_id: int | str | None = None
    estimates: tuple = ()

    record_type = SCHEDULED
    _TIMES = ("announced_at", "available_at", "received_at", "ingested_at", "scheduled_for", "target_time", "effective_time", "revision_time")
    _REQUIRED = {"scheduled_announcement": ("announced_at", "scheduled_for"), "forecast": ("announced_at", "target_time"), "future_effective": ("announced_at", "effective_time")}
    _ESTIMABLE = ("announced_at", "available_at", "scheduled_for", "target_time", "effective_time", "revision_time")

    def __post_init__(self):
        if self.kind not in SCHEDULED_KINDS:
            raise TemporalError(f"kind must be one of {SCHEDULED_KINDS}")
        for name in self._TIMES:
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, to_utc_ns(v, name))
        for name in self._REQUIRED[self.kind]:
            if getattr(self, name) is None:
                raise TemporalError(f"a {self.kind} states {name}")
        foreign = {"scheduled_announcement": ("target_time", "effective_time"), "forecast": ("scheduled_for", "effective_time"), "future_effective": ("scheduled_for", "target_time")}[self.kind]
        for name in foreign:
            if getattr(self, name) is not None:
                raise TemporalError(f"a {self.kind} does not carry {name}")
        ests = _estimates(self.estimates)
        for e in ests:
            if e.field not in self._ESTIMABLE:
                raise TemporalError(f"{e.field} cannot be estimated on a scheduled record")
            if getattr(self, e.field) is None:
                raise TemporalError(f"{e.field} is marked estimated but carries no value")
        object.__setattr__(self, "estimates", ests)
        if self.revision_id is not None and (isinstance(self.revision_id, bool) or not isinstance(self.revision_id, (int, str))):
            raise TemporalError("revision_id is an integer or a label")
        v = self.violations()
        if v:
            raise TemporalError(v[0])

    def violations(self) -> list:
        out = []
        for a, b, why in (("announced_at", "available_at", "nobody can use information before it is announced"), ("announced_at", "received_at", "a response cannot be received before it was announced"),
                          ("received_at", "ingested_at", "the platform cannot write a response before it received it"), ("announced_at", "revision_time", "the first revision cannot predate the announcement")):
            x, y = getattr(self, a), getattr(self, b)
            if x is not None and y is not None and y < x:
                out.append(f"{b} is before {a}: {why}")
        if self.kind == "scheduled_announcement" and self.scheduled_for < self.announced_at:
            out.append("scheduled_for is before announced_at: a schedule looks forward")
        if self.kind == "forecast" and not self.target_time > self.announced_at:
            out.append("target_time is not after announced_at: a forecast is about the future of its announcement")
        return out

    def status(self, name: str) -> str:
        if name not in self._TIMES:
            raise TemporalError(f"{name!r} is not a temporal field of a scheduled record")
        if getattr(self, name) is None:
            return "missing"
        return "estimated" if any(e.field == name for e in self.estimates) else "observed"

    def visible_at(self, t) -> bool:
        return self.available_at is not None and self.available_at <= to_utc_ns(t, "decision time")

    def in_force_at(self, t) -> bool:
        """Future-effective information is in force at ``t`` iff it is available AND ``effective_time <= t``; other kinds are never 'in force' (they describe a future event)."""
        if self.kind != "future_effective":
            return False
        t = to_utc_ns(t, "decision time")
        return self.available_at is not None and self.available_at <= t and self.effective_time <= t

    def as_dict(self) -> dict:
        d: dict = {"schema_version": SCHEMA_VERSION, "record_type": SCHEDULED, "kind": self.kind}
        for n in self._TIMES:
            v = getattr(self, n)
            d[n] = None if v is None else instant_key(v)
        d["revision_id"] = self.revision_id
        d["estimates"] = [e.as_dict() for e in self.estimates]
        return d

    @classmethod
    def from_mapping(cls, m: Mapping, *, tz_policy: TimezonePolicy | None = None) -> ScheduledRecord:
        m = dict(m)
        ver, typ = m.pop("schema_version", SCHEMA_VERSION), m.pop("record_type", SCHEDULED)
        if ver != SCHEMA_VERSION or typ != SCHEDULED:
            raise TemporalError(f"not a version-{SCHEMA_VERSION} {SCHEDULED} record")
        unknown = set(m) - {f.name for f in fields(cls)}
        if unknown:
            raise TemporalError(f"unknown field(s) {sorted(unknown)}")
        kw = {k: (None if v is None else to_utc_ns(v, k, policy=tz_policy)) if k in cls._TIMES else (_estimates(v or ()) if k == "estimates" else v) for k, v in m.items()}
        return cls(**kw)


# ------------------------------------------------------------------------------------------------------------------ migration from version 1
def from_v1(rec: TemporalRecord, *, known_time_as: str | None = None) -> TemporalRecordV2:
    """A v1 :class:`~src.dataplatform.temporal.TemporalRecord` as a v2 record. Pure: the v1 record is not changed and nothing is stored.

    ``publication_time -> source_published_at``, ``receipt_time -> received_at``, ``ingestion_time -> ingested_at``, ``available_time -> available_at``; the others keep their name. v1 ``known_time`` has TWO
    possible meanings and the caller must say which one this record used (``known_time_as``): ``source_known_at`` (the raw store: source-side knowability) or ``available_at`` (the bitemporal adapters:
    the platform knows it, assumed usable at once; ``available_time`` must then be absent or equal). A record without ``known_time`` needs no statement. A v1 text ``latency_policy`` becomes a
    :class:`~src.dataplatform.latency.LatencyPolicy` marked ``legacy_unstructured``, which can never satisfy a formal point-in-time claim; a legacy-policy availability is carried as an ESTIMATE."""
    if not isinstance(rec, TemporalRecord):
        raise TemporalError("from_v1 takes a v1 TemporalRecord")
    kw: dict = {v2: getattr(rec, v1) for v1, v2 in V1_RENAMES.items() if getattr(rec, v1) is not None}
    estimates: list = []
    if rec.known_time is not None:
        if known_time_as not in KNOWN_TIME_MEANINGS:
            raise TemporalError(f"a v1 record carries known_time, which is ambiguous: say whether it was source-side knowability or platform availability (known_time_as one of {KNOWN_TIME_MEANINGS})")
        if known_time_as == "available_at":
            if "available_at" in kw and kw["available_at"] != rec.known_time:
                raise TemporalError("known_time_as='available_at' but the record also has a different available_time: the two meanings are not the same here")
            kw["available_at"] = rec.known_time
            estimates.append(Estimate("available_at", "v1:known_time_assumed_available", (), "migrated from v1 known_time: the platform's knowledge was assumed usable at once"))
        else:
            kw["source_known_at"] = rec.known_time
    elif known_time_as is not None and known_time_as not in KNOWN_TIME_MEANINGS:
        raise TemporalError(f"known_time_as must be one of {KNOWN_TIME_MEANINGS}")
    lp = None
    if rec.latency_policy is not None:
        from .latency import adapt_legacy_text
        lp = adapt_legacy_text(rec.latency_policy)
        if "available_at" in kw and not any(e.field == "available_at" for e in estimates):
            estimates.append(Estimate("available_at", "v1:legacy_latency_text", (), "availability was derived under an unstructured v1 latency_policy text"))
    return TemporalRecordV2(**kw, revision_id=rec.revision_id, estimates=tuple(estimates), latency_policy=lp)


def read_record(m: Mapping, *, known_time_as: str | None = None, tz_policy: TimezonePolicy | None = None):
    """Read a stored temporal mapping of ANY schema version. No ``schema_version`` key (or 1) = v1 (``TemporalRecord.as_dict`` / raw-store ``temporal``); 2 = this module. An unknown or future version is
    refused with :class:`TemporalError` (never read as the nearest known one). Idempotent: reading the ``as_dict`` of the result gives an equal record."""
    if not isinstance(m, Mapping):
        raise TemporalError("a temporal record is a mapping")
    ver = m.get("schema_version", 1)
    if isinstance(ver, bool) or ver not in (1, SCHEMA_VERSION):
        raise TemporalError(f"unknown temporal schema_version {ver!r}: this reader knows 1 and {SCHEMA_VERSION}")
    if ver == SCHEMA_VERSION:
        return (ScheduledRecord if m.get("record_type", OBSERVED) == SCHEDULED else TemporalRecordV2).from_mapping(m, tz_policy=tz_policy)
    body = {k: v for k, v in m.items() if k != "schema_version"}
    if "known_time" in body and body["known_time"] is not None and known_time_as is None:
        raise TemporalError("a v1 record carries known_time, which is ambiguous: pass known_time_as='source_known_at' (raw-store meaning) or 'available_at' (bitemporal-adapter meaning)")
    lp = body.pop("latency_policy", None)
    from .temporal import TIME_FIELDS
    v1 = TemporalRecord.from_mapping({k: (to_utc_ns(v, k, policy=tz_policy) if k in TIME_FIELDS and v is not None else v) for k, v in body.items()})
    if lp is not None:
        v1 = v1.replace(latency_policy=lp)
    return from_v1(v1, known_time_as=known_time_as)


def check_revision_chain_v2(chain) -> None:
    """The v1 chain rule on v2 records: ids present and distinct; ``revision_time`` and ``available_at`` do not move back."""
    seen = set()
    for i, r in enumerate(chain):
        if r.revision_id is None:
            raise TemporalError(f"revision {i} has no revision_id")
        if r.revision_id in seen:
            raise TemporalError(f"revision_id {r.revision_id!r} repeats")
        seen.add(r.revision_id)
        if i:
            p = chain[i - 1]
            for f_ in ("revision_time", "available_at"):
                a, b = getattr(p, f_), getattr(r, f_)
                if a is not None and b is not None and b < a:
                    raise TemporalError(f"revision {i} has {f_} before its predecessor: revisions must not move back in time")


def as_of_v2(records: Iterable[TemporalRecordV2], t, key: Callable[[TemporalRecordV2], Any] | None = None) -> dict:
    """Per key the record with the greatest ``(available_at, revision_time, position)`` among those with ``available_at <= t`` (same rule as v1 ``as_of``). Invalid records are refused, a record without
    ``available_at`` is not visible. Default key: ``valid_time`` else ``event_time``."""
    t = to_utc_ns(t, "decision time")
    key = key or (lambda r: r.valid_time if r.valid_time is not None else r.event_time)
    floor = pd.Timestamp.min.tz_localize("UTC")
    view: dict = {}
    best: dict = {}
    for i, r in enumerate(records):
        if not isinstance(r, TemporalRecordV2):
            raise TemporalError(f"record {i} is not a TemporalRecordV2")
        r.validate()
        if r.available_at is None or r.available_at > t:
            continue
        k = key(r)
        if k is None:
            raise TemporalError("a visible record has no key (valid_time/event_time absent)")
        rank = (r.available_at, r.revision_time if r.revision_time is not None else floor, i)
        if k not in best or rank > best[k]:
            best[k], view[k] = rank, r
    return view


__all__ = ["SCHEMA_VERSION", "OBSERVED", "SCHEDULED", "TIME_FIELDS_V2", "NEVER_ESTIMATED", "INVARIANTS_V2", "KNOWN_TIME_MEANINGS", "SCHEDULED_KINDS", "TimezonePolicy", "Estimate", "TemporalRecordV2", "ScheduledRecord",
           "to_utc_ns", "instant_key", "from_v1", "read_record", "check_revision_chain_v2", "as_of_v2"]
