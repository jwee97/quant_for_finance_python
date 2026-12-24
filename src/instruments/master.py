"""Instrument master: stable internal ids, identifier history with validity intervals, an issuer link, lifecycle events and explicit coverage (rows P24.04.01 and P24.04.02).

Design (all synthetic-fixture driven; nothing here calls an identifier service):

* **Stable ids.** ``add_instrument`` mints an internal id (``INS-00000001``...) that never changes. A ticker rename or a CUSIP change is a change of *identifier*, not of instrument. A ticker that a different
  issuer later uses is a different instrument with its own id. Delisted instruments keep their id forever.
* **Two clocks, never mixed.** Every identifier assertion has a validity interval ``[valid_from, valid_to)`` (half open, UTC instants; ``valid_to=None`` is open) and a separate ``known_at`` (when the
  assertion became available). ``resolve(scheme, value, as_of)`` reads the assertions known at ``known_at`` (default: ``as_of`` itself, i.e. "what a researcher could have known that day"); a rename announced
  after its effective date is therefore invisible before it was announced. Passing a later ``known_at`` is the explicit hindsight reading and is flagged on the result.
* **Append-only.** Records are frozen and never edited. A correction or the closing of an open interval is a NEW assertion with the same key (instrument, scheme, value, exchange, valid_from) and a later
  ``known_at``; the view at a knowledge time is the latest assertion per key known by then. Rewriting events recorded after a date cannot change what was visible earlier (tested).
* **No guessing.** Overlapping intervals for one (scheme, value, exchange) across instruments, or two values of one scheme for one instrument/exchange at the same time, are refused when written
  (checked at every knowledge time the write could affect) and an ambiguous lookup raises ``AmbiguousIdentifier`` listing the candidates. A missing identifier raises ``IdentifierNotFound`` carrying the
  coverage label, so "not in the master" and "the master is incomplete here" are different statements.
* **Coverage** is declared per scheme (and for the universe) as ``complete`` / ``incomplete`` / ``unavailable`` with an effective and a known time. No declaration means ``unavailable``.
* **Lifecycle** (P24.04.02): ``listing``, ``delisting``, ``merger`` and ``ticker_change`` events carry an effective and a known time. A delisting or merger carries the terminal return policy and its source on the
  instrument (``supplied`` / ``zero_optimistic`` / ``performance_loss`` / ``missing``); ``missing`` is flagged and never read as zero. ``universe_on`` uses ``listing <= as_of < delisting``.

Limits: no check digits are verified for CUSIP/ISIN (format only); no external lookup; issuer is fixed per instrument; Parquet persistence is not provided (JSON with a SHA-256 checksum is).

Adapters (documented, pure, read-only; this layer-2 module never imports ``fundamentals`` or ``research``): ``import_security_master_rows`` maps plain rows of the ``fundamentals`` security master
(``security_aliases`` / ``issuer_links`` columns) into an ``InstrumentMaster``; ``universe_events`` yields ``(security, kind, effective, known)`` tuples that ``research.universe_pit.PitUniverse.record`` accepts;
``delisting_policy`` returns ``policy`` / ``delist_return`` keywords for ``research.datalayer.apply_delisting``. The ``fundamentals`` alias table stores no known time, so the importer needs one (``known_at``
argument or a per-row ``known_at``); with one blanket value the import is a hindsight import and is labelled so.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from ..utils.timeparse import as_timestamp, parse_time, refuse_naive_clock_time

ASSET_CLASSES = ("equity", "etf", "future", "option", "crypto", "rate", "fx", "index")
SCHEMES = ("ticker", "cusip", "isin", "figi", "exchange_code", "contract_symbol", "occ_symbol")
COVERAGE = ("complete", "incomplete", "unavailable")
LIFECYCLE = ("listing", "delisting", "merger", "ticker_change")
TERMINAL_POLICIES = ("supplied", "zero_optimistic", "performance_loss", "missing")
UNIVERSE_KEY = "universe"
FORMAT = "instrument_master/1"

_PATTERNS = {"cusip": re.compile(r"[A-Z0-9]{9}"), "isin": re.compile(r"[A-Z]{2}[A-Z0-9]{9}[0-9]"), "figi": re.compile(r"BBG[A-Z0-9]{9}"), "occ_symbol": re.compile(r"[A-Z0-9 ]{6}\d{6}[CP]\d{8}")}   # used with fullmatch: '$' would accept a trailing newline
_MONTHS = "FGHJKMNQUVXZ"


class InstrumentMasterError(ValueError):
    """Base class: a refused write or lookup."""


class OverlapError(InstrumentMasterError):
    """A write that would make an identifier ambiguous."""


class AmbiguousIdentifier(InstrumentMasterError):
    def __init__(self, message: str, candidates: list[str]):
        super().__init__(message)
        self.candidates = list(candidates)


class IdentifierNotFound(InstrumentMasterError):
    def __init__(self, message: str, coverage: str):
        super().__init__(message)
        self.coverage = coverage


class CoverageError(InstrumentMasterError):
    """The master declares no usable coverage for the question."""


# ------------------------------------------------------------------------------------------------------------------------------------ time
def _t(x, name: str):
    """A UTC instant. Date-only text and tz-aware values are accepted; a naive timestamp WITH a clock time is refused (its zone is unknown); all other refusals come from the shared parser."""
    x = refuse_naive_clock_time(x, name, InstrumentMasterError)
    try:
        return parse_time(x, name, InstrumentMasterError)
    except InstrumentMasterError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InstrumentMasterError(f"{name}: {exc}") from exc


def _opt(x, name):
    return None if x is None else _t(x, name)


def _s(t) -> str | None:
    return None if t is None else t.isoformat() + "Z"


# ------------------------------------------------------------------------------------------------------------------------------------ records
@dataclass(frozen=True)
class Instrument:
    instrument_id: str
    asset_class: str
    issuer_id: str
    known_at: str
    seq: int

    def __post_init__(self) -> None:                                  # a record is rebuilt from a stored payload: a stored time that is not an instant is refused here
        _t(self.known_at, "known_at")


@dataclass(frozen=True)
class IdentifierAssertion:
    seq: int
    instrument_id: str
    scheme: str
    value: str
    exchange: str
    valid_from: str
    valid_to: str | None
    known_at: str
    source: str = ""

    @property
    def key(self) -> tuple:
        return (self.instrument_id, self.scheme, self.value, self.exchange, self.valid_from)

    def __post_init__(self) -> None:                                  # a record is rebuilt from a stored payload: a stored time that is not an instant is refused here
        start, end = _t(self.valid_from, "valid_from"), _opt(self.valid_to, "valid_to")
        _t(self.known_at, "known_at")
        if end is not None and end < start:
            raise InstrumentMasterError(f"IdentifierAssertion: valid_to ({self.valid_to}) is before valid_from ({self.valid_from})")


@dataclass(frozen=True)
class LifecycleEvent:
    seq: int
    instrument_id: str
    kind: str
    effective: str
    known_at: str
    successor_id: str | None = None
    terminal_policy: str | None = None
    terminal_return: float | None = None
    policy_source: str = ""
    note: str = ""

    def __post_init__(self) -> None:                                  # a record is rebuilt from a stored payload: a stored time that is not an instant is refused here
        _t(self.effective, "effective"), _t(self.known_at, "known_at")


@dataclass(frozen=True)
class CoverageDeclaration:
    seq: int
    key: str
    status: str
    effective: str
    known_at: str
    note: str = ""

    def __post_init__(self) -> None:                                  # a record is rebuilt from a stored payload: a stored time that is not an instant is refused here
        _t(self.effective, "effective"), _t(self.known_at, "known_at")


@dataclass(frozen=True)
class Resolution:
    instrument_id: str
    scheme: str
    value: str
    as_of: str
    known_at: str
    coverage: str
    hindsight: bool

    def __post_init__(self) -> None:                                  # a record is rebuilt from a stored payload: a stored time that is not an instant is refused here
        _t(self.as_of, "as_of"), _t(self.known_at, "known_at")


@dataclass(frozen=True)
class UniverseResult:
    as_of: str
    known_at: str
    ids: tuple
    excluded_no_listing: tuple
    coverage: str
    hindsight: bool

    def __post_init__(self) -> None:                                  # a record is rebuilt from a stored payload: a stored time that is not an instant is refused here
        _t(self.as_of, "as_of"), _t(self.known_at, "known_at")


def _ascii_upper(x, what: str, strip: bool = True) -> str:
    """Upper-case an identifier WITHOUT Unicode case folding. ``str.upper()`` is not an identity-preserving normalisation ('ß' -> 'SS', 'ı' -> 'I'): the asserted value would be silently changed, and two different
    values could collapse into one. Rule: identifier text must be ASCII (every scheme here is ASCII-only); anything else is refused, never altered."""
    s = str(x)
    if not s.isascii():
        raise InstrumentMasterError(f"{what} {s!r} contains non-ASCII characters: identifiers are ASCII only and are never case-folded")
    if strip:
        s = s.strip(" \t\r\n")                                       # only ordinary padding is stripped; any other control character, anywhere, is refused below
    if any(ord(c) < 32 or ord(c) == 127 for c in s):
        raise InstrumentMasterError(f"{what} {s!r} contains a control character")
    return s.upper()


def _exch(x) -> str:
    return _ascii_upper(x, "exchange")


def _norm_value(scheme: str, value) -> str:
    v = _ascii_upper(value, "identifier value")
    if scheme == "occ_symbol":
        v = _ascii_upper(value, "identifier value", strip=False)
    if not v:
        raise InstrumentMasterError("an identifier value is required")
    pat = _PATTERNS.get(scheme)
    if pat is not None and not pat.fullmatch(v):
        raise InstrumentMasterError(f"{scheme} {value!r} has the wrong format")
    return v


def _overlap(a_from, a_to, b_from, b_to) -> bool:
    return (a_to is None or b_from < a_to) and (b_to is None or a_from < b_to)


# ------------------------------------------------------------------------------------------------------------------------------------ master
class InstrumentMaster:
    def __init__(self) -> None:
        self._instruments: dict[str, Instrument] = {}
        self._assertions: list[IdentifierAssertion] = []
        self._events: list[LifecycleEvent] = []
        self._coverage: list[CoverageDeclaration] = []
        self._counter = 0

    # ---------------------------------------------------------------------------------------------------------------------------- writing
    def add_instrument(self, asset_class: str, issuer_id: str, known_at, instrument_id: str | None = None) -> str:
        if asset_class not in ASSET_CLASSES:
            raise InstrumentMasterError(f"asset_class must be one of {list(ASSET_CLASSES)}")
        if not str(issuer_id).strip():
            raise InstrumentMasterError("an issuer id is required (use a distinct id for an unknown issuer: no guessing)")
        k = _t(known_at, "known_at")
        if instrument_id is None:
            self._counter += 1
            while f"INS-{self._counter:08d}" in self._instruments:
                self._counter += 1
            instrument_id = f"INS-{self._counter:08d}"
        elif not isinstance(instrument_id, str) or not instrument_id or not re.fullmatch(r"\S+", instrument_id) or any(unicodedata.category(c)[0] in "CZ" or c in INVISIBLE_ID_CHARS for c in instrument_id):
            raise InstrumentMasterError("an explicit instrument id must be a non-empty string without whitespace, control or invisible (format/zero-width/BOM, default-ignorable filler or variation-selector) characters (it is the stable key every consumer uses)")
        elif instrument_id in self._instruments:
            raise InstrumentMasterError(f"instrument {instrument_id} already exists")
        elif instrument_id.upper() == "__COVERAGE__":
            raise InstrumentMasterError("'__coverage__' is reserved (the universe consumer uses it for coverage rows)")
        self._instruments[instrument_id] = Instrument(instrument_id, asset_class, str(issuer_id).strip(), _s(k), len(self._instruments))
        return instrument_id

    def add_identifier(self, instrument_id: str, scheme: str, value, valid_from, valid_to=None, known_at=None, exchange: str = "", source: str = "") -> IdentifierAssertion:
        """Assert that ``value`` identified the instrument over ``[valid_from, valid_to)``. ``known_at`` defaults to ``valid_from`` (no earlier knowledge assumed)."""
        inst = self._instrument(instrument_id)
        if scheme not in SCHEMES:
            raise InstrumentMasterError(f"scheme must be one of {list(SCHEMES)}")
        vf, vt = _t(valid_from, "valid_from"), _opt(valid_to, "valid_to")
        if vt is not None and vt <= vf:
            raise InstrumentMasterError("valid_to must be after valid_from (half-open interval)")
        k = vf if known_at is None else _t(known_at, "known_at")
        if k < _t(inst.known_at, "known_at"):
            raise InstrumentMasterError("an identifier cannot be known before its instrument is")
        cand = IdentifierAssertion(len(self._assertions), instrument_id, scheme, _norm_value(scheme, value), _exch(exchange), _s(vf), _s(vt), _s(k), str(source))
        prior = [a for a in self._assertions if a.key == cand.key]
        if prior and k < max(_t(a.known_at, "k") for a in prior):
            raise InstrumentMasterError("a revision cannot be known before the assertion it revises")
        self._check_with(cand)
        self._assertions.append(cand)
        return cand

    def change_identifier(self, instrument_id: str, scheme: str, new_value, effective, known_at, exchange: str = "", source: str = "") -> IdentifierAssertion:
        """A rename / CUSIP change: close the open interval of the current value at ``effective`` (a revision known at ``known_at``) and open the new one. The instrument id does not change."""
        eff, k = _t(effective, "effective"), _t(known_at, "known_at")
        exch = _exch(exchange)
        cur = [a for a in self._view(k).values() if a.instrument_id == instrument_id and a.scheme == scheme and a.exchange == exch and a.valid_to is None]
        if len(cur) != 1:
            raise InstrumentMasterError(f"expected exactly one open {scheme} for {instrument_id} at the known time, found {len(cur)}")
        old = cur[0]
        if eff <= _t(old.valid_from, "valid_from"):
            raise InstrumentMasterError("the change is not after the start of the current value")
        self._check_batch([IdentifierAssertion(len(self._assertions), old.instrument_id, old.scheme, old.value, old.exchange, old.valid_from, _s(eff), _s(k), old.source),
                           IdentifierAssertion(len(self._assertions) + 1, instrument_id, scheme, _norm_value(scheme, new_value), exch, _s(eff), None, _s(k), str(source))])
        self._assertions.append(IdentifierAssertion(len(self._assertions), old.instrument_id, old.scheme, old.value, old.exchange, old.valid_from, _s(eff), _s(k), old.source))
        new = IdentifierAssertion(len(self._assertions), instrument_id, scheme, _norm_value(scheme, new_value), exch, _s(eff), None, _s(k), str(source))
        self._assertions.append(new)
        if scheme == "ticker":
            self._events.append(LifecycleEvent(len(self._events), instrument_id, "ticker_change", _s(eff), _s(k), note=f"{old.value}->{new.value}"))
        return new

    def record_event(self, instrument_id: str, kind: str, effective, known_at=None, successor_id: str | None = None, terminal_policy: str | None = None, terminal_return: float | None = None,
                     policy_source: str = "", note: str = "") -> LifecycleEvent:
        self._instrument(instrument_id)
        if kind not in LIFECYCLE:
            raise InstrumentMasterError(f"kind must be one of {list(LIFECYCLE)}")
        eff = _t(effective, "effective")
        k = eff if known_at is None else _t(known_at, "known_at")
        if kind in ("delisting", "merger"):
            if terminal_policy not in TERMINAL_POLICIES:
                raise InstrumentMasterError(f"a {kind} needs a terminal_policy in {list(TERMINAL_POLICIES)}")
            if terminal_policy == "supplied":
                if terminal_return is None or not math.isfinite(float(terminal_return)) or float(terminal_return) <= -1.0:
                    raise InstrumentMasterError("policy 'supplied' needs a finite terminal_return > -1")
                if not str(policy_source).strip():
                    raise InstrumentMasterError("policy 'supplied' needs the source of the return")
            elif terminal_return is not None:
                raise InstrumentMasterError(f"policy {terminal_policy!r} takes no terminal_return")
            if terminal_policy in ("zero_optimistic", "performance_loss") and not str(policy_source).strip():
                raise InstrumentMasterError("an assumed terminal policy must name its source")
            if self._terminal(instrument_id, None) is not None:
                raise InstrumentMasterError("the instrument already has a terminal event")
            if successor_id is not None:
                self._instrument(successor_id)
            lst = [e for e in self._events if e.instrument_id == instrument_id and e.kind == "listing"]
            if lst and eff <= max(_t(e.effective, "e") for e in lst):
                raise InstrumentMasterError("a terminal event must be after EVERY listing of the instrument (a delisting between two listings would make the master and the universe adapter disagree: universe_on() ends the instrument for good, the adapter re-admits it at the later listing)")
        elif terminal_policy is not None or terminal_return is not None:
            raise InstrumentMasterError("only a delisting or merger carries a terminal policy")
        elif kind == "listing":
            end = self._terminal(instrument_id, None)
            if end is not None and eff >= _t(end.effective, "e"):
                raise InstrumentMasterError("a listing cannot be recorded at or after the instrument's terminal event: a re-listing is a NEW instrument (otherwise the master and the universe adapter would disagree)")
        if kind == "merger" and successor_id is None:
            raise InstrumentMasterError("a merger names the successor instrument")
        ev = LifecycleEvent(len(self._events), instrument_id, kind, _s(eff), _s(k), successor_id, terminal_policy,
                            None if terminal_return is None else float(terminal_return), str(policy_source), str(note))
        self._events.append(ev)
        return ev

    def delist(self, instrument_id: str, effective, known_at=None, terminal_policy: str = "missing", terminal_return: float | None = None, policy_source: str = "", note: str = "") -> LifecycleEvent:
        """Record the delisting and close every identifier of the instrument still open at ``effective`` (revisions known at ``known_at``), so the ticker is free for another issuer."""
        eff = _t(effective, "effective")
        k = eff if known_at is None else _t(known_at, "known_at")
        ev = self.record_event(instrument_id, "delisting", eff, k, terminal_policy=terminal_policy, terminal_return=terminal_return, policy_source=policy_source, note=note)
        for a in list(self._view(k).values()):
            if a.instrument_id == instrument_id and (a.valid_to is None or _t(a.valid_to, "v") > eff) and _t(a.valid_from, "v") < eff:
                self._assertions.append(IdentifierAssertion(len(self._assertions), a.instrument_id, a.scheme, a.value, a.exchange, a.valid_from, _s(eff), _s(k), a.source))
        return ev

    def declare_coverage(self, key: str, status: str, effective, known_at=None, note: str = "") -> CoverageDeclaration:
        """``key`` is an identifier scheme or ``'universe'``. From ``effective`` (known from ``known_at``) the history is ``status``."""
        if key not in SCHEMES + (UNIVERSE_KEY,):
            raise InstrumentMasterError(f"coverage key must be one of {list(SCHEMES) + [UNIVERSE_KEY]}")
        if status not in COVERAGE:
            raise InstrumentMasterError(f"status must be one of {list(COVERAGE)}")
        eff = _t(effective, "effective")
        k = eff if known_at is None else _t(known_at, "known_at")
        d = CoverageDeclaration(len(self._coverage), key, status, _s(eff), _s(k), note)
        self._coverage.append(d)
        return d

    # ---------------------------------------------------------------------------------------------------------------------------- views
    def _instrument(self, instrument_id: str) -> Instrument:
        if instrument_id not in self._instruments:
            raise InstrumentMasterError(f"no such instrument {instrument_id!r}")
        return self._instruments[instrument_id]

    def _view(self, known_at, pool=None) -> dict:
        """Latest assertion per key known at ``known_at`` (ties by sequence)."""
        out: dict = {}
        for a in (self._assertions if pool is None else pool):
            if _t(a.known_at, "k") > known_at:
                continue
            cur = out.get(a.key)
            if cur is None or (_t(a.known_at, "k"), a.seq) >= (_t(cur.known_at, "k"), cur.seq):
                out[a.key] = a
        return out

    @staticmethod
    def _violations(view: dict) -> str | None:
        items = list(view.values())
        for i, a in enumerate(items):
            af, at = _t(a.valid_from, "f"), _opt(a.valid_to, "t")
            for b in items[i + 1:]:
                if a.scheme != b.scheme:
                    continue
                bf, bt = _t(b.valid_from, "f"), _opt(b.valid_to, "t")
                if not _overlap(af, at, bf, bt):
                    continue
                if a.value == b.value and a.exchange == b.exchange:
                    return f"{a.scheme} {a.value} ({a.exchange or 'no exchange'}) overlaps for {a.instrument_id} and {b.instrument_id}"
                if a.instrument_id == b.instrument_id and a.exchange == b.exchange:
                    return f"{a.instrument_id} would carry two {a.scheme} values ({a.value}, {b.value}) at once"
        return None

    def _check_batch(self, new: list[IdentifierAssertion]) -> None:
        times = {_t(a.known_at, "k") for a in new}
        for a in self._assertions:
            ka = _t(a.known_at, "k")
            if ka >= min(times):
                times.add(ka)
        for k in sorted(times):
            msg = self._violations(self._view(k, self._assertions + new))
            if msg:
                raise OverlapError(f"refused (view known at {k.isoformat()}): {msg}")

    def _check_with(self, cand: IdentifierAssertion) -> None:
        self._check_batch([cand])

    def _coverage_at(self, key: str, as_of, known_at) -> str:
        best = None
        for d in self._coverage:
            if d.key != key or _t(d.known_at, "k") > known_at or _t(d.effective, "e") > as_of:
                continue
            rank = (_t(d.effective, "e"), _t(d.known_at, "k"), d.seq)
            if best is None or rank >= best[0]:
                best = (rank, d.status)
        return "unavailable" if best is None else best[1]

    def coverage(self, key: str, as_of, known_at=None) -> str:
        a = _t(as_of, "as_of")
        return self._coverage_at(key, a, a if known_at is None else _t(known_at, "known_at"))

    # ---------------------------------------------------------------------------------------------------------------------------- reading
    def resolve(self, scheme: str, value, as_of, exchange: str | None = None, known_at=None) -> Resolution:
        """The one instrument carrying ``value`` at ``as_of`` as known at ``known_at`` (default ``as_of``). Raises ``AmbiguousIdentifier`` or ``IdentifierNotFound``; never guesses."""
        if scheme not in SCHEMES:
            raise InstrumentMasterError(f"scheme must be one of {list(SCHEMES)}")
        a = _t(as_of, "as_of")
        k = a if known_at is None else _t(known_at, "known_at")
        v = _norm_value(scheme, value)
        exch = None if exchange is None else _exch(exchange)
        hits = []
        for x in self._view(k).values():
            if x.scheme != scheme or x.value != v or (exch is not None and x.exchange != exch):
                continue
            if _t(x.valid_from, "f") <= a and (x.valid_to is None or a < _t(x.valid_to, "t")) and _t(self._instruments[x.instrument_id].known_at, "k") <= k:
                hits.append(x.instrument_id)
        ids = sorted(set(hits))
        cov = self._coverage_at(scheme, a, k)
        if not ids:
            raise IdentifierNotFound(f"{scheme} {v} is not recorded for {a.isoformat()} (coverage {cov})", cov)
        if len(ids) > 1:
            raise AmbiguousIdentifier(f"{scheme} {v} identifies several instruments at {a.isoformat()}: {ids}; give the exchange", ids)
        return Resolution(ids[0], scheme, v, _s(a), _s(k), cov, k > a)

    def identifiers(self, instrument_id: str, as_of, known_at=None) -> dict:
        """The identifiers of the instrument at ``as_of`` as known at ``known_at``: ``{(scheme, exchange): value}``."""
        self._instrument(instrument_id)
        a = _t(as_of, "as_of")
        k = a if known_at is None else _t(known_at, "known_at")
        return {(x.scheme, x.exchange): x.value for x in self._view(k).values()
                if x.instrument_id == instrument_id and _t(x.valid_from, "f") <= a and (x.valid_to is None or a < _t(x.valid_to, "t"))}

    def history(self, instrument_id: str, scheme: str, known_at=None, exchange: str = "") -> list[dict]:
        """The identifier intervals of one scheme as known at ``known_at`` (default: everything recorded)."""
        self._instrument(instrument_id)
        view = self._view(_t("2262-01-01", "k") if known_at is None else _t(known_at, "known_at"))
        rows = [x for x in view.values() if x.instrument_id == instrument_id and x.scheme == scheme and x.exchange == _exch(exchange)]
        return [asdict(x) for x in sorted(rows, key=lambda x: _t(x.valid_from, "f"))]

    def issuer(self, instrument_id: str) -> str:
        return self._instrument(instrument_id).issuer_id

    def instruments_of_issuer(self, issuer_id: str) -> list[str]:
        return sorted(i.instrument_id for i in self._instruments.values() if i.issuer_id == issuer_id)

    def _events_known(self, known_at, kinds=None) -> list[LifecycleEvent]:
        return [e for e in self._events if _t(e.known_at, "k") <= known_at and (kinds is None or e.kind in kinds)]

    def _terminal(self, instrument_id: str, known_at) -> LifecycleEvent | None:
        evs = [e for e in self._events if e.instrument_id == instrument_id and e.kind in ("delisting", "merger") and (known_at is None or _t(e.known_at, "k") <= known_at)]
        return min(evs, key=lambda e: (_t(e.effective, "e"), e.seq)) if evs else None

    def terminal_policy(self, instrument_id: str, known_at=None) -> dict | None:
        """The terminal return policy attached to the instrument, with its source, as known at ``known_at`` (default: all recorded). ``missing_return`` is True when no return is recorded."""
        self._instrument(instrument_id)
        e = self._terminal(instrument_id, None if known_at is None else _t(known_at, "known_at"))
        if e is None:
            return None
        return {"instrument_id": instrument_id, "event": e.kind, "effective": e.effective, "known_at": e.known_at, "policy": e.terminal_policy, "terminal_return": e.terminal_return,
                "policy_source": e.policy_source, "missing_return": e.terminal_policy == "missing", "successor_id": e.successor_id}

    def universe_on(self, as_of, known_at=None, asset_class: str | None = None, allow_incomplete: bool = False) -> UniverseResult:
        """Instruments listed on ``as_of`` (``listing <= as_of < delisting/merger``) using events known at ``known_at`` (default ``as_of``). An instrument without a listing event is reported, not included.
        Coverage ``unavailable`` raises; ``incomplete`` raises unless ``allow_incomplete`` (the result is then labelled)."""
        a = _t(as_of, "as_of")
        k = a if known_at is None else _t(known_at, "known_at")
        cov = self._coverage_at(UNIVERSE_KEY, a, k)
        if cov == "unavailable" or (cov == "incomplete" and not allow_incomplete):
            raise CoverageError(f"universe coverage is {cov} at {a.isoformat()}")
        ids, nolist = [], []
        for inst in self._instruments.values():
            if _t(inst.known_at, "k") > k or (asset_class is not None and inst.asset_class != asset_class):
                continue
            lst = [_t(e.effective, "e") for e in self._events_known(k, ("listing",)) if e.instrument_id == inst.instrument_id]
            if not lst:
                nolist.append(inst.instrument_id)
                continue
            if min(lst) > a:
                continue
            t = self._terminal(inst.instrument_id, k)
            if t is not None and _t(t.effective, "e") <= a:
                continue
            ids.append(inst.instrument_id)
        return UniverseResult(_s(a), _s(k), tuple(sorted(ids)), tuple(sorted(nolist)), cov, k > a or cov == "incomplete")

    def manifest_entries(self, instrument_ids, known_at=None) -> list[dict]:
        """Terminal policy + source per instrument, for a dataset manifest; instruments without a terminal event are listed with ``policy=None``."""
        out = []
        for i in instrument_ids:
            p = self.terminal_policy(i, known_at)
            out.append(p if p is not None else {"instrument_id": i, "policy": None, "missing_return": False, "event": None})
        return out

    # ---------------------------------------------------------------------------------------------------------------------------- persistence
    def to_payload(self) -> dict:
        return {"instruments": [asdict(i) for i in self._instruments.values()], "assertions": [asdict(a) for a in self._assertions], "events": [asdict(e) for e in self._events],
                "coverage": [asdict(c) for c in self._coverage]}

    def save(self, path) -> str:
        """JSON with a SHA-256 over the canonical payload; returns the digest."""
        payload = self.to_payload()
        digest = _digest(payload)
        Path(path).write_text(json.dumps({"format": FORMAT, "sha256": digest, "payload": payload}, sort_keys=True, indent=1), encoding="utf-8")
        return digest

    @classmethod
    def load(cls, path) -> "InstrumentMaster":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("format") != FORMAT or "payload" not in doc:
            raise InstrumentMasterError("not an instrument master file")
        if _digest(doc["payload"]) != doc.get("sha256"):
            raise InstrumentMasterError("checksum mismatch: the file was modified or damaged")
        return cls.from_payload(doc["payload"])

    @classmethod
    def from_payload(cls, p: dict) -> "InstrumentMaster":
        m = cls()
        for i in p["instruments"]:
            m.add_instrument(i["asset_class"], i["issuer_id"], i["known_at"], i["instrument_id"])
        for a in p["assertions"]:
            m.add_identifier(a["instrument_id"], a["scheme"], a["value"], a["valid_from"], a["valid_to"], a["known_at"], a["exchange"], a["source"])
        for e in p["events"]:
            if e["kind"] == "ticker_change":
                m._events.append(LifecycleEvent(len(m._events), **{k: v for k, v in e.items() if k != "seq"}))
            else:
                m.record_event(e["instrument_id"], e["kind"], e["effective"], e["known_at"], e["successor_id"], e["terminal_policy"], e["terminal_return"], e["policy_source"], e["note"])
        for c in p["coverage"]:
            m.declare_coverage(c["key"], c["status"], c["effective"], c["known_at"], c["note"])
        if m.to_payload() != p:
            raise InstrumentMasterError("the stored records do not replay to the same master")
        return m


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------------------------------------------ symbols
def occ_symbol(root: str, expiry, right: str, strike: float) -> str:
    """OCC option symbol: root padded to 6, YYMMDD, C/P, strike x 1000 in 8 digits. Round-trips with ``parse_occ_symbol``."""
    r = _ascii_upper(root, "root")
    if not r or len(r) > 6 or not r.isalnum():
        raise InstrumentMasterError("OCC root is 1-6 alphanumerics")
    if right not in ("C", "P", "call", "put"):
        raise InstrumentMasterError("right is C/P")
    s = float(strike) * 1000
    if not math.isfinite(s) or s <= 0 or abs(s - round(s)) > 1e-6 or s >= 1e8:
        raise InstrumentMasterError("strike must be positive with at most 3 decimals and below 100000")
    _t(expiry, "expiry")                                                                         # every refusal of the shared parser, naive clock times included
    d = as_timestamp(expiry.strip() if isinstance(expiry, str) else expiry, name="expiry", error=InstrumentMasterError)   # the calendar date AS WRITTEN, in its own zone: an expiry is a date, and converting 23:00-05:00 to UTC would move it to the next day
    return f"{r:<6}{d:%y%m%d}{'C' if right in ('C', 'call') else 'P'}{int(round(s)):08d}"


def parse_occ_symbol(sym: str) -> dict:
    if not _PATTERNS["occ_symbol"].fullmatch(sym):
        raise InstrumentMasterError(f"not an OCC symbol: {sym!r}")
    root, yy, mm, dd, right, k = sym[:6].strip(), sym[6:8], sym[8:10], sym[10:12], sym[12], sym[13:]
    return {"root": root, "expiry": f"20{yy}-{mm}-{dd}", "right": right, "strike": int(k) / 1000.0}


def futures_symbol(root: str, delivery_year: int, delivery_month: int) -> str:
    """Exchange-style contract symbol: root + month code (F G H J K M N Q U V X Z) + two-digit year. ``parse_futures_symbol`` inverts it (the century is NOT recoverable: it is returned as a two-digit year)."""
    r = _ascii_upper(root, "root")
    if not r.isalpha() or not (1 <= int(delivery_month) <= 12) or not (0 <= int(delivery_year) <= 9999):
        raise InstrumentMasterError("bad futures root, month or year")
    return f"{r}{_MONTHS[int(delivery_month) - 1]}{int(delivery_year) % 100:02d}"


def parse_futures_symbol(sym: str) -> dict:
    m = re.match(r"^([A-Z]+)([FGHJKMNQUVXZ])(\d{2})$", sym)
    if not m:
        raise InstrumentMasterError(f"not a futures contract symbol: {sym!r}")
    return {"root": m.group(1), "delivery_month": _MONTHS.index(m.group(2)) + 1, "year2": int(m.group(3))}


# ------------------------------------------------------------------------------------------------------------------------------------ adapters (read-only, pure)
def import_security_master_rows(master: InstrumentMaster, securities: list[dict], aliases: list[dict], issuer_links: list[dict] | None = None, known_at=None, asset_class: str = "equity") -> dict:
    """Map plain rows of the ``fundamentals`` security master into ``master``. ``securities``: ``security_id``, ``ticker``, ``exchange``. ``aliases``: ``security_id``, ``ticker``, ``exchange``, ``valid_from``,
    ``valid_to`` (INCLUSIVE last day there; converted to the half-open end here), optional ``known_at``. ``issuer_links``: ``security_id``, ``issuer_id`` (else the issuer is ``fundamentals:<security_id>``).
    ``known_at`` is required unless every alias row has its own: the source stores none, so a blanket value is a hindsight import and the result says so. Returns the id map."""
    issuer = {int(r["security_id"]): str(r["issuer_id"]) for r in (issuer_links or [])}
    idmap: dict[int, str] = {}
    by_sec: dict[int, list[dict]] = {}
    for r in aliases:
        by_sec.setdefault(int(r["security_id"]), []).append(r)
    blanket = known_at is not None
    for s in securities:
        sid = int(s["security_id"])
        rows = by_sec.get(sid) or [{"security_id": sid, "ticker": s["ticker"], "exchange": s.get("exchange", ""), "valid_from": "1900-01-01", "valid_to": None}]
        ks = [r.get("known_at", known_at) for r in rows]
        if any(k is None for k in ks):
            raise InstrumentMasterError("the security master stores no known time: pass known_at or a per-alias known_at")
        iid = master.add_instrument(asset_class, issuer.get(sid, f"fundamentals:{sid}"), min(_t(k, "known_at") for k in ks))
        idmap[sid] = iid
        for r, k in zip(rows, ks):
            end = None if r.get("valid_to") in (None, "") else _t(r["valid_to"], "valid_to") + (_t("1970-01-02", "d") - _t("1970-01-01", "d"))
            master.add_identifier(iid, "ticker", r["ticker"], r["valid_from"], end, k, r.get("exchange") or "", source=f"fundamentals.security_master:{sid}")
    return {"id_map": idmap, "hindsight_import": blanket}


def universe_events(master: InstrumentMaster, known_at=None) -> list[tuple]:
    """``(security, kind, effective, known)`` rows for ``research.universe_pit.PitUniverse.record`` (``add`` for listing, ``delist`` for delisting/merger), from events known at ``known_at`` (default all).

    ``PitUniverse.record`` refuses ``known < effective`` (a membership change is not an event of the universe before it takes effect). An event ANNOUNCED ahead of its effective date therefore enters the
    universe at ``known = max(announced, effective)``: the announcement stays in the master (see :func:`universe_announcements`) but the universe sees the change only when it takes effect, which is the
    conservative point-in-time reading. Consequently an event announced but not yet effective at ``known_at`` is not yet in the rows."""
    k = _t("2262-01-01", "k") if known_at is None else _t(known_at, "known_at")
    kind = {"listing": "add", "delisting": "delist", "merger": "delist"}
    rows = []
    for e in master._events_known(_t("2262-01-01", "k"), tuple(kind)):
        eff, ann = _t(e.effective, "e"), _t(e.known_at, "k")
        seen = max(eff, ann)
        if seen <= k:
            rows.append((security_key(master, e.instrument_id), kind[e.kind], e.effective, _s(seen)))
    return sorted(rows, key=lambda r: (r[2], r[3], r[0]))


# Characters that render as nothing but are NOT in Unicode categories C or Z (Default_Ignorable_Code_Point members and the Braille blank): an id 'AB' and 'AB<one of these>' would look identical (W1D-M3).
INVISIBLE_ID_CHARS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u2800\u3164\uffa0") | frozenset(chr(c) for c in range(0xFE00, 0xFE10)) | frozenset(chr(c) for c in range(0xE0100, 0xE01F0))


def security_key(master: InstrumentMaster, instrument_id: str) -> str:
    """The security identifier :func:`universe_events` writes for an instrument. ``PitUniverse`` strips and UPPER-CASES every identifier, so two instruments whose ids differ only by case (``abc`` and ``ABC``: two
    instruments here, because the master is case-sensitive) would become ONE security there and a delisting of one would end the other (W1C-M7). The id is its own key unless another id has the same upper-case
    spelling; then the id that already IS upper case keeps its spelling and every other one is written ``<UPPER>~<seq>`` (``seq`` = the instrument's creation order), which is unique and, when an explicit id already spells that key (``ABC~1``), is extended with trailing ``~`` until no id has that spelling (two generated keys differ in ``seq``, so they never collide with each other). A key is stable as long as no new id takes its spelling. Look an
    instrument up in the universe with this function, not with its raw id, when ids collide."""
    inst = master._instrument(instrument_id)
    up = instrument_id.upper()
    if instrument_id == up or sum(1 for i in master._instruments if i.upper() == up) == 1:
        return instrument_id
    taken = {i.upper() for i in master._instruments}
    key = f"{up}~{inst.seq}"
    while key.upper() in taken:                                                                 # an explicit id may spell the generated key ('ABC~1'): append '~' until the key is nobody's spelling (W1D-M1)
        key += "~"
    return key


def universe_announcements(master: InstrumentMaster, known_at=None) -> list[tuple]:
    """``(security, kind, effective, announced)`` for events announced strictly BEFORE they take effect and known at ``known_at`` (default all): the information :func:`universe_events` withholds from the universe
    until the effective date. For a decision-time consumer that may legitimately act on an announcement; ``PitUniverse`` itself cannot store it."""
    k = _t("2262-01-01", "k") if known_at is None else _t(known_at, "known_at")
    kind = {"listing": "add", "delisting": "delist", "merger": "delist"}
    return sorted(((security_key(master, e.instrument_id), kind[e.kind], e.effective, e.known_at) for e in master._events_known(k, tuple(kind)) if _t(e.known_at, "k") < _t(e.effective, "e")),
                  key=lambda r: (r[3], r[2], r[0]))


class DelistingPolicy(dict):
    """The keyword arguments of ``research.datalayer.apply_delisting`` (``delist_date``, ``policy``, ``delist_return``) as a plain dict, so ``apply_delisting(r, **delisting_policy(...))`` works.
    The extra facts (``missing_return``, ``policy_source``) live in :attr:`info`. For backward compatibility ``p['missing_return']`` and ``p['policy_source']`` still READ through to ``info``, but they are not keys
    (not iterated, not splatted, not serialised): use ``.info``."""

    info: dict

    def copy(self):
        out = DelistingPolicy(self)
        out.info = dict(getattr(self, "info", {}))
        return out

    __copy__ = copy

    def __missing__(self, key):
        info = getattr(self, "info", None)                         # a policy built without .info (DelistingPolicy(p), p | {}) has none: a plain missing key (KeyError), never AttributeError
        if info and key in info:
            return info[key]
        raise KeyError(key)


def delisting_policy(master: InstrumentMaster, instrument_id: str, known_at=None) -> dict:
    """Keywords for ``research.datalayer.apply_delisting`` (``delist_date``, ``policy``, ``delist_return``; exactly those keys, so ``**`` works). A ``missing`` policy returns ``policy=None`` and
    ``.info['missing_return']`` True: the caller must choose explicitly; it is never read as zero. ``.info`` also carries ``policy_source``."""
    p = master.terminal_policy(instrument_id, known_at)
    if p is None:
        raise InstrumentMasterError(f"{instrument_id} has no terminal event")
    out = DelistingPolicy(delist_date=p["effective"], policy=None if p["missing_return"] else p["policy"], delist_return=p["terminal_return"])
    out.info = {"missing_return": p["missing_return"], "policy_source": p["policy_source"]}
    return out
