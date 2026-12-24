"""Structured latency policy (owner directive Part B; replaces the free-text ``latency_policy`` of the v1 temporal contract; PHASE_II P24.08.01, P24.13.02 support).

A latency policy states HOW a platform ``available_at`` is obtained from the timestamps a source gives: which timestamp fields it uses, what delay it adds (a fixed delay, a business-day lag or a calendar rule),
what data it applies to, which assumptions it makes and how uncertain they are, and what happens when the timing information is missing. It is a validated, versioned, hashable object, not prose.

* ``basis``: ``observed`` (the availability was recorded when it happened, e.g. the platform's own receipt of a push) or ``assumed`` (derived by a rule). An ASSUMED policy requires named assumptions and a
  statement of uncertainty, and the availability it produces is labelled ``estimated``; it is never labelled ``observed`` (:meth:`LatencyPolicy.derive`).
* ``fallback``: what the policy does when a field it needs is missing: ``refuse`` (default) or ``label_exploratory`` (an EXPLORATORY build records the datum without availability and warns; a FORMAL build
  always refuses, whatever the policy says).
* FAIL CLOSED: :func:`gate_build` is the check a point-in-time dataset build runs. In ``formal`` mode a record whose timing is missing, whose policy is ``legacy_unstructured`` or whose availability is not backed
  by a policy raises :class:`LatencyError`. In ``exploratory`` mode the same cases produce a warning and the label ``timing_missing`` / ``legacy_unstructured``; nothing is invented.
* LEGACY: a v1 string (e.g. ``"available_time = known_time (...)"``) is accepted through :func:`adapt_legacy_text`, which returns a policy flagged ``legacy_unstructured``: it keeps the text, can be read and
  hashed, and can NEVER satisfy a formal point-in-time claim.

Business-day lags use a stated zone (:class:`~src.dataplatform.temporal_v2.TimezonePolicy` rules for the release time: a release time that does not exist or is ambiguous on the target day is refused unless the
timezone policy disambiguates it), weekends and an explicit holiday list (no hidden calendar: the holidays are part of the policy and of its hash).

Layer 2: standard library, pandas, ``dataplatform`` only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from ..utils.timeparse import as_timestamp
from .temporal import TemporalError
from .temporal_v2 import TIME_FIELDS_V2, Estimate, TemporalRecordV2, TimezonePolicy, instant_key, to_utc_ns

POLICY_SCHEMA = 1
BASES = ("observed", "assumed")
FALLBACKS = ("refuse", "label_exploratory")
DELAY_KINDS = ("fixed", "business_day_lag", "calendar_days_after")
DATA_TYPES = ("price_bar", "quote_trade", "macro_release", "fundamental_filing", "corporate_action", "reference_data", "event", "other")
MODES = ("formal", "exploratory")
MAX_DELAY_DAYS = 3660
POLICY_ID = re.compile(r"[a-z][a-z0-9_.:-]{2,79}")


class LatencyError(TemporalError):
    """A latency policy that is invalid, or a point-in-time claim that its timing information cannot support."""


# ------------------------------------------------------------------------------------------------------------------ delay rules
@dataclass(frozen=True)
class DelayRule:
    """How the delay is computed from the base instant (the LATEST of the policy's timestamp fields).

    * ``fixed``: ``base + delay_seconds`` (a non-negative finite number of seconds, at most 10 years);
    * ``business_day_lag``: the ``days``-th business day after the LOCAL date of ``base`` in ``zone`` (weekends and ``holidays`` skipped), at the local ``release_time`` (``HH:MM[:SS]``), then to UTC;
    * ``calendar_days_after``: ``base + days`` calendar days, at ``release_time`` local (``days`` may be 0).
    ``timezone`` is the :class:`TimezonePolicy` for the local clock (required for the two calendar kinds). ``holidays``: ISO dates."""
    kind: str
    delay_seconds: float | None = None
    days: int | None = None
    release_time: str | None = None
    timezone: TimezonePolicy | None = None
    holidays: tuple = ()

    def __post_init__(self):
        if self.kind not in DELAY_KINDS:
            raise LatencyError(f"delay kind must be one of {DELAY_KINDS}")
        if self.kind == "fixed":
            d = self.delay_seconds
            if isinstance(d, bool) or not isinstance(d, (int, float)) or d != d or d in (float("inf"), float("-inf")) or d < 0 or d > MAX_DELAY_DAYS * 86400:
                raise LatencyError("a fixed delay is a finite number of seconds, 0 or more (at most ten years)")
            if self.days is not None or self.release_time is not None or self.timezone is not None or self.holidays:
                raise LatencyError("a fixed delay takes delay_seconds only")
            return
        if self.delay_seconds is not None:
            raise LatencyError(f"a {self.kind} rule takes days, not delay_seconds")
        lo = 0 if self.kind == "calendar_days_after" else 1
        if isinstance(self.days, bool) or not isinstance(self.days, int) or not lo <= self.days <= MAX_DELAY_DAYS:
            raise LatencyError(f"{self.kind}: days is a whole number from {lo} to {MAX_DELAY_DAYS}")
        if not isinstance(self.release_time, str) or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?", self.release_time):
            raise LatencyError(f"{self.kind}: release_time is a local clock time HH:MM or HH:MM:SS")
        if not isinstance(self.timezone, TimezonePolicy):
            raise LatencyError(f"{self.kind}: a calendar rule needs a TimezonePolicy for its local clock")
        hs = []
        for h in self.holidays:
            try:
                m = re.fullmatch(r"([0-9]{4})-([0-9]{2})-([0-9]{2})", h) if isinstance(h, str) else None
                if m is None:
                    raise ValueError(h)
                hs.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
            except ValueError:
                raise LatencyError(f"holidays are ISO dates YYYY-MM-DD (got {h!r})") from None
        if self.kind == "calendar_days_after" and hs:
            raise LatencyError("holidays apply to business_day_lag only")
        object.__setattr__(self, "holidays", tuple(sorted({h.isoformat() for h in hs})))

    def as_dict(self) -> dict:
        return {"kind": self.kind, "delay_seconds": self.delay_seconds, "days": self.days, "release_time": self.release_time, "timezone": None if self.timezone is None else self.timezone.as_dict(),
                "holidays": list(self.holidays)}

    @classmethod
    def from_mapping(cls, m: Mapping) -> DelayRule:
        m = dict(m)
        unknown = set(m) - {"kind", "delay_seconds", "days", "release_time", "timezone", "holidays"}
        if unknown:
            raise LatencyError(f"unknown delay rule key(s) {sorted(unknown)}")
        tz = m.get("timezone")
        return cls(m.get("kind"), m.get("delay_seconds"), m.get("days"), m.get("release_time"), None if tz is None else (tz if isinstance(tz, TimezonePolicy) else TimezonePolicy(**dict(tz))), tuple(m.get("holidays") or ()))

    def apply(self, base: pd.Timestamp) -> pd.Timestamp:
        """The availability instant for ``base`` (aware UTC). ``base`` must be an aware instant: None / NaN / NaT / '' / a naive time are refused with :class:`LatencyError` (a missing base has no availability;
        a naive one would silently be read in some zone). A result outside the nanosecond range (about 1678..2262) is a :class:`LatencyError`, not a pandas overflow."""
        if base is None or base is pd.NaT or (isinstance(base, float) and base != base) or (isinstance(base, str) and not base.strip()):
            raise LatencyError("the base instant is missing (None / NaN / NaT / empty): no availability can be derived")
        if isinstance(base, np.datetime64):
            raise LatencyError("the base instant is a naive numpy datetime64: give an aware timestamp")
        if not isinstance(base, datetime):                                                   # pd.Timestamp is a datetime; text and numbers are not instants
            raise LatencyError(f"the base instant is an aware Timestamp / datetime, got {type(base).__name__}")
        base = to_utc_ns(base, "base instant", error=LatencyError)
        if base is pd.NaT or pd.isna(base):
            raise LatencyError("the base instant is NaT")
        try:
            return self._apply(base)
        except (OverflowError, pd.errors.OutOfBoundsDatetime, pd.errors.OutOfBoundsTimedelta) as exc:
            raise LatencyError(f"the availability is outside the representable nanosecond range: {exc}") from None

    def _apply(self, base: pd.Timestamp) -> pd.Timestamp:
        if self.kind == "fixed":
            return (base + pd.Timedelta(seconds=float(self.delay_seconds))).as_unit("ns")
        tz = self.timezone
        local = base.tz_convert(tz.zone)
        day = local.date()
        if self.kind == "business_day_lag":
            hol = set(self.holidays)
            left = self.days
            while left:
                day = day + timedelta(days=1)
                if day.weekday() < 5 and day.isoformat() not in hol:
                    left -= 1
        else:
            day = day + timedelta(days=self.days)
        naive = as_timestamp(f"{day.isoformat()} {self.release_time}", name="release time", error=LatencyError)
        out = to_utc_ns(naive, "release time", policy=tz, error=LatencyError)
        if out < base:                                                               # a zero-day calendar rule at a release time earlier than the base would make availability precede it
            raise LatencyError("the computed availability precedes its base instant: the release time of a 0-day rule must not be earlier than the base")
        return out


# ------------------------------------------------------------------------------------------------------------------ the policy
@dataclass(frozen=True)
class LatencyPolicy:
    """See the module docstring. ``timestamp_fields`` are names of the v2 temporal fields the delay is added to (the latest present one is the base; all must be present or the datum has missing timing)."""
    policy_id: str
    version: int
    basis: str
    source: str
    timestamp_fields: tuple
    delay: DelayRule | None
    data_type: str
    assumptions: tuple = ()
    uncertainty: str = ""
    fallback: str = "refuse"
    legacy_unstructured: bool = False
    legacy_text: str = ""

    def __post_init__(self):
        if self.legacy_unstructured:
            if not isinstance(self.legacy_text, str) or not self.legacy_text.strip():
                raise LatencyError("a legacy policy keeps the original text")
            if self.delay is not None or self.timestamp_fields:
                raise LatencyError("a legacy_unstructured policy has no delay rule and no timestamp fields: it is text only")
            object.__setattr__(self, "assumptions", tuple(self.assumptions))
            return
        if not isinstance(self.policy_id, str) or not POLICY_ID.fullmatch(self.policy_id):
            raise LatencyError("policy_id is lower-case text (letters, digits and . _ : -), 3 to 80 characters")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise LatencyError("version is a whole number from 1")
        if self.basis not in BASES:
            raise LatencyError(f"basis is one of {BASES}")
        if not isinstance(self.source, str) or not self.source.strip():
            raise LatencyError("a policy names its source (the provider or document the timing comes from)")
        if isinstance(self.timestamp_fields, (str, bytes)) or not isinstance(self.timestamp_fields, (tuple, list)):
            raise LatencyError(f"timestamp_fields is a tuple of field names, got {type(self.timestamp_fields).__name__}")
        fields_ = tuple(self.timestamp_fields)
        if not fields_ or len(set(fields_)) != len(fields_) or any(f not in TIME_FIELDS_V2 or f in ("available_at", "decision_time") for f in fields_):
            raise LatencyError(f"timestamp_fields: one or more distinct v2 temporal fields other than available_at and decision_time (got {fields_!r})")
        if not isinstance(self.delay, DelayRule):
            raise LatencyError("a structured policy has a DelayRule")
        if self.data_type not in DATA_TYPES:
            raise LatencyError(f"data_type is one of {DATA_TYPES}")
        if self.fallback not in FALLBACKS:
            raise LatencyError(f"fallback is one of {FALLBACKS}")
        ass = tuple(self.assumptions)
        if any(not isinstance(a, str) or not a.strip() for a in ass):
            raise LatencyError("assumptions are non-empty texts")
        if self.basis == "assumed" and (not ass or not isinstance(self.uncertainty, str) or not self.uncertainty.strip()):
            raise LatencyError("an ASSUMED policy states its assumptions and its uncertainty")
        if self.basis == "observed" and self.delay.kind != "fixed":
            raise LatencyError("an OBSERVED policy records the delay that happened; a calendar rule is an assumption (use basis 'assumed')")
        object.__setattr__(self, "timestamp_fields", fields_)
        object.__setattr__(self, "assumptions", ass)

    # -- identity
    def as_dict(self) -> dict:
        return {"schema": POLICY_SCHEMA, "policy_id": self.policy_id, "version": self.version, "basis": self.basis, "source": self.source, "timestamp_fields": list(self.timestamp_fields),
                "delay": None if self.delay is None else self.delay.as_dict(), "data_type": self.data_type, "assumptions": list(self.assumptions), "uncertainty": self.uncertainty,
                "fallback": self.fallback, "legacy_unstructured": self.legacy_unstructured, "legacy_text": self.legacy_text}

    def identity(self) -> str:
        """``latency-v1:<sha256>`` of the canonical content: a change of any field, the holiday list included, is a different identity."""
        body = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        return "latency-v1:" + hashlib.sha256(("latency-policy/v1\n" + body).encode("ascii")).hexdigest()

    @classmethod
    def from_mapping(cls, m: Mapping) -> LatencyPolicy:
        m = dict(m)
        if m.pop("schema", POLICY_SCHEMA) != POLICY_SCHEMA:
            raise LatencyError("unknown latency policy schema")
        unknown = set(m) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise LatencyError(f"unknown latency policy key(s) {sorted(unknown)}")
        d = m.get("delay")
        m["delay"] = None if d is None else (d if isinstance(d, DelayRule) else DelayRule.from_mapping(d))
        m["timestamp_fields"] = tuple(m.get("timestamp_fields") or ())
        m["assumptions"] = tuple(m.get("assumptions") or ())
        return cls(**m)

    @property
    def can_satisfy_formal(self) -> bool:
        return not self.legacy_unstructured

    # -- derivation
    def derive(self, record: TemporalRecordV2, *, mode: str = "formal") -> AvailabilityResult:
        """The availability this policy gives ``record``: ``AvailabilityResult(available_at, status, ...)``.

        ``observed`` only when the policy is ``basis='observed'`` AND every base field is itself observed; otherwise ``estimated``. A missing base field: formal -> :class:`LatencyError`; exploratory ->
        ``timing_missing`` with a warning if ``fallback == 'label_exploratory'`` else :class:`LatencyError`. A legacy policy never derives anything (:class:`LatencyError` in formal mode, label in exploratory)."""
        if mode not in MODES:
            raise LatencyError(f"mode is one of {MODES}")
        if self.legacy_unstructured:
            if mode == "formal":
                raise LatencyError(f"policy is legacy_unstructured ({self.legacy_text!r}): it can never satisfy a formal point-in-time claim; supply a structured LatencyPolicy")
            return AvailabilityResult(None, "legacy_unstructured", self.identity(), (f"legacy unstructured latency text {self.legacy_text!r}: no availability derived",))
        missing = [f for f in self.timestamp_fields if getattr(record, f) is None]
        if missing:
            msg = f"policy {self.policy_id} v{self.version} needs {list(self.timestamp_fields)} but {missing} is missing"
            if mode == "formal" or self.fallback == "refuse":
                raise LatencyError(msg + ": the availability cannot be derived and none is invented")
            return AvailabilityResult(None, "timing_missing", self.identity(), (msg + " (exploratory: datum kept without availability)",))
        base = max(getattr(record, f) for f in self.timestamp_fields)
        out = self.delay.apply(base)
        observed_inputs = all(record.status(f) == "observed" for f in self.timestamp_fields)
        status = "observed" if self.basis == "observed" and observed_inputs else "estimated"
        return AvailabilityResult(out, status, self.identity(), (), base)

    def apply(self, record: TemporalRecordV2, *, mode: str = "formal") -> TemporalRecordV2:
        """``record`` with ``available_at`` filled from this policy (and the policy attached). A record that already has a DIFFERENT available_at is refused: a policy fills a gap, it does not overwrite."""
        res = self.derive(record, mode=mode)
        if res.available_at is None:
            return record.replace(latency_policy=self)
        if record.available_at is not None and record.available_at != res.available_at:
            raise LatencyError("the record already carries a different available_at: a policy does not overwrite an observation")
        ests = tuple(e for e in record.estimates if e.field != "available_at")
        if res.status == "estimated":
            ests += (Estimate("available_at", f"latency_policy:{self.policy_id}:v{self.version}", self.timestamp_fields, "; ".join(self.assumptions)),)
        return record.replace(available_at=res.available_at, estimates=ests, latency_policy=self)


@dataclass(frozen=True)
class AvailabilityResult:
    available_at: pd.Timestamp | None
    status: str                       # observed | estimated | timing_missing | legacy_unstructured
    policy_identity: str
    warnings: tuple = ()
    base: pd.Timestamp | None = None

    def __post_init__(self):
        for name in ("available_at", "base"):
            v = getattr(self, name)
            if v is None:
                continue
            if not isinstance(v, pd.Timestamp) or v is pd.NaT or v.tzinfo is None:
                raise LatencyError(f"{name} is an aware pandas Timestamp (or None), got {type(v).__name__} {v!r}")
        if self.status not in ("observed", "estimated", "timing_missing", "legacy_unstructured"):
            raise LatencyError(f"status is observed | estimated | timing_missing | legacy_unstructured, got {self.status!r}")
        if not isinstance(self.policy_identity, str) or not self.policy_identity:
            raise LatencyError("policy_identity is a non-empty text")
        if self.status in ("observed", "estimated") and self.available_at is None:
            raise LatencyError(f"status {self.status!r} needs an available_at")


def adapt_legacy_text(text: Any) -> LatencyPolicy:
    """The documented legacy adapter: a v1 free-text ``latency_policy`` becomes a policy with ``legacy_unstructured=True``. It preserves the text, is hashable and serialisable, and can never satisfy a
    formal claim (:meth:`LatencyPolicy.derive` and :func:`gate_build` refuse it in formal mode)."""
    if not isinstance(text, str) or not text.strip():
        raise LatencyError("a legacy latency_policy is non-empty text")
    return LatencyPolicy(policy_id="legacy.unstructured", version=1, basis="assumed", source="legacy text", timestamp_fields=(), delay=None, data_type="other", legacy_unstructured=True, legacy_text=text)


def coerce(policy: Any) -> LatencyPolicy:
    """A structured policy, a mapping describing one, or a legacy string, as a :class:`LatencyPolicy`."""
    if isinstance(policy, LatencyPolicy):
        return policy
    if isinstance(policy, str):
        return adapt_legacy_text(policy)
    if isinstance(policy, Mapping):
        return LatencyPolicy.from_mapping(policy)
    raise LatencyError("a latency policy is a LatencyPolicy, a mapping or a legacy text")


# ------------------------------------------------------------------------------------------------------------------ the build gate
@dataclass
class BuildReport:
    mode: str
    labels: list = field(default_factory=list)      # one per record: observed | estimated | timing_missing | legacy_unstructured
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(label in ("observed", "estimated") for label in self.labels)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "labels": list(self.labels), "warnings": list(self.warnings), "estimated": sum(1 for x in self.labels if x == "estimated"), "ok": self.ok}


def gate_build(records: Sequence[TemporalRecordV2], *, mode: str = "formal", require_policy_for_estimates: bool = True) -> BuildReport:
    """What a point-in-time dataset build does with the timing of ``records``.

    Per record: ``available_at`` observed -> ``observed``; present and ESTIMATED -> ``estimated`` (formal builds allow it only when a structured, non-legacy policy backs it and the label travels with the
    dataset); absent -> missing timing. FORMAL mode raises :class:`LatencyError` at the first record that is missing, legacy-backed, or estimated without a structured policy. EXPLORATORY mode never raises
    for these: it labels (``timing_missing``, ``legacy_unstructured``) and adds a warning. Nothing is filled in."""
    if mode not in MODES:
        raise LatencyError(f"mode is one of {MODES}")
    rep = BuildReport(mode)
    for i, r in enumerate(records):
        if not isinstance(r, TemporalRecordV2):
            raise LatencyError(f"record {i} is not a TemporalRecordV2")
        lp = r.latency_policy
        st = r.status("available_at")
        label, why = st, ""
        if st == "missing":
            label, why = "timing_missing", "available_at is missing"
        elif lp is not None and lp.legacy_unstructured:
            label, why = "legacy_unstructured", f"availability rests on a legacy unstructured latency text ({lp.legacy_text!r})"
        elif st == "estimated" and require_policy_for_estimates and (lp is None):
            label, why = "timing_missing", "available_at is estimated but no structured latency policy backs it"
        if label in ("observed", "estimated") and lp is not None and not lp.legacy_unstructured:
            # the attached policy must REPRODUCE the record's availability and agree with its observed/estimated label (an unrelated policy re-wrapped onto a record launders it)
            try:
                res = lp.derive(r, mode="exploratory")
            except LatencyError as exc:
                label, why = "timing_missing", f"the attached latency policy cannot derive the availability ({exc})"
            else:
                if res.available_at is None or res.available_at != r.available_at:
                    label, why = "timing_missing", f"the attached latency policy {lp.policy_id} v{lp.version} does not reproduce available_at (policy gives {res.available_at}, record has {r.available_at})"
                elif label == "observed" and res.status != "observed":
                    label, why = "timing_missing", f"available_at is labelled observed but the attached latency policy {lp.policy_id} gives only an {res.status} availability"
        if label in ("timing_missing", "legacy_unstructured"):
            msg = f"record {i}: {why}"
            if mode == "formal":
                raise LatencyError(f"formal point-in-time build refused: {msg}")
            rep.warnings.append(msg)
        rep.labels.append(label)
    return rep


__all__ = ["LatencyError", "DelayRule", "LatencyPolicy", "AvailabilityResult", "BuildReport", "adapt_legacy_text", "coerce", "gate_build", "BASES", "FALLBACKS", "DELAY_KINDS", "DATA_TYPES", "MODES", "instant_key"]
