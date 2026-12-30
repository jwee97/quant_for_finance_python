"""Bridge adapters from two existing time models onto the canonical temporal contract (ADR-0001, OD-01; the layer-2 contract is ``src/dataplatform/temporal.py``, these adapters sit in layer 6 where both
sides may be imported).

READ-ONLY VIEWS. Nothing here edits the engine, the market-data store or :class:`src.research.datalayer.BitemporalStore`; the adapters read rows and build :class:`TemporalRecord` objects, and the inverse
functions rebuild the source's own row fields. Each adapter is TOTAL on the fields both sides carry, INVERTIBLE on them, and REFUSES (does not guess) a field the source does not have.

Engine (``marketdata.schema.normalise_events`` frame; the engine processes a data event from its ``available_at`` on)
    ``timestamp`` -> ``event_time``; ``available_at`` -> ``available_time`` (REQUIRED: the engine's own rule is that availability is stated, not guessed); ``revision`` -> ``revision_id`` when present.
    ``vendor_timestamp`` is NOT mapped (the engine does not say whether it is the publication or the receipt time; ADR-0001 table: publication and receipt are absent for the engine).
    Engine clocks are naive UTC; the adapter reads them as UTC (``naive="utc"``), which is how the engine itself reads them. An engine :class:`~src.engine.events.Event` of kind ``market`` has
    ``ts_ns`` = the instant it became available (the engine delivers data in availability order); any other kind is an engine-internal event and has no data timestamps, so it is refused.

Bitemporal store (``BitemporalStore.as_of`` / ``all_revisions`` rows: ``valid_time``, ``known_time``, ``revision``)
    ``valid_time`` -> ``valid_time`` (and ``event_time`` only when the caller states ``point_observation=True``: ADR-0001 maps a point observation's valid time to its event time, a period value's
    does not); ``known_time`` -> ``known_time`` AND ``available_time`` (the store has no separate latency: this is an assumption, recorded in ``latency_policy`` so that ``known_le_available`` is checked);
    ``revision`` (0 = first release) -> ``revision_id``. The store has no publication, receipt, revision or ingestion time: those stay absent, and the inverse refuses a record that carries them.
    Stored ``known_time`` is rounded UP to the millisecond by the store (:func:`src.research.datalayer._iso`); the adapter keeps the stored value, it does not undo the rounding.
"""

from __future__ import annotations

from ..utils.timeparse import refuse_naive_clock_time

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..utils.timeparse import as_timestamp
from ..dataplatform.temporal import STRICT, TemporalError, TemporalRecord, normalise_utc

BITEMPORAL_LATENCY_POLICY = "available_time = known_time (BitemporalStore has no separate latency; ADR-0001)"


def _missing(v) -> bool:
    return v is None or (not isinstance(v, str) and bool(pd.isna(v)))


def _need(row: Mapping, name: str, who: str):
    if name not in row or _missing(row[name]):
        raise TemporalError(f"{who}: '{name}' is missing; the bridge does not fabricate it")
    return row[name]


# ------------------------------------------------------------------------------------------------------------------ engine
def from_engine_event_row(row: Mapping) -> TemporalRecord:
    """One row of the canonical engine event frame -> record (``event_time``, ``available_time``, ``revision_id``). Refuses a row without ``timestamp`` or ``available_at``."""
    rec = TemporalRecord(event_time=normalise_utc(_need(row, "timestamp", "engine event"), "timestamp", naive="utc"),
                         available_time=normalise_utc(_need(row, "available_at", "engine event"), "available_at", naive="utc"),
                         revision_id=None if _missing(row.get("revision")) else _revision(row["revision"]))
    return rec.validate(STRICT)


def _revision(v):
    return int(v) if isinstance(v, np.integer) else v


def from_engine_events(frame: pd.DataFrame) -> list[TemporalRecord]:
    """Every row of an engine event frame, in the frame's order."""
    return [from_engine_event_row(r) for r in frame.to_dict("records")]


def to_engine_event_row(rec: TemporalRecord) -> dict:
    """Inverse: ``{"timestamp", "available_at"[, "revision"]}`` as naive UTC (the engine's clock). Refuses a record that carries a field the engine cannot hold, or lacks ``event_time`` / ``available_time``."""
    extra = set(rec.carried()) - {"event_time", "available_time", "revision_id"}
    if extra:
        raise TemporalError(f"the engine event frame cannot carry {sorted(extra)}: refusing to drop them silently")
    if rec.event_time is None or rec.available_time is None:
        raise TemporalError("an engine event needs event_time and available_time")
    out = {"timestamp": rec.event_time.tz_localize(None), "available_at": rec.available_time.tz_localize(None)}
    if rec.revision_id is not None:
        out["revision"] = rec.revision_id
    return out


def engine_event_available_time(event) -> pd.Timestamp:
    """``available_time`` of an engine :class:`~src.engine.events.Event` of kind ``market`` (``ts_ns`` is its delivery instant, naive UTC nanoseconds). Other kinds are refused."""
    if getattr(event, "kind", None) != "market":
        raise TemporalError(f"an engine event of kind {getattr(event, 'kind', None)!r} is not a data event: it has no availability time")
    return normalise_utc(as_timestamp(event.ts_ns, unit="ns"), "Event.ts_ns", naive="utc")


# ------------------------------------------------------------------------------------------------------------------ bitemporal store
def from_bitemporal_row(row: Mapping, point_observation: bool = False) -> TemporalRecord:
    """One ``BitemporalStore`` row (needs ``valid_time`` and ``known_time``; ``revision`` optional) -> record. ``point_observation=True`` also sets ``event_time = valid_time`` (ADR-0001 mapping for an instant
    observation); the default leaves ``event_time`` absent."""
    v = normalise_utc(_need(row, "valid_time", "bitemporal row"), "valid_time", naive="utc")
    k = normalise_utc(_need(row, "known_time", "bitemporal row"), "known_time", naive="utc")
    rec = TemporalRecord(event_time=v if point_observation else None, valid_time=v, known_time=k, available_time=k,
                         revision_id=None if _missing(row.get("revision")) else _revision(row["revision"]), latency_policy=BITEMPORAL_LATENCY_POLICY)
    return rec.validate(STRICT)


def to_bitemporal_row(rec: TemporalRecord) -> dict:
    """Inverse: ``{"valid_time", "known_time"[, "revision"]}`` as aware UTC. Refuses a record the store cannot represent: a field it has no column for, or ``available_time`` different from ``known_time``."""
    extra = set(rec.carried()) - {"valid_time", "known_time", "available_time", "revision_id", "latency_policy", "event_time"}
    if extra:
        raise TemporalError(f"the bitemporal store cannot carry {sorted(extra)}: refusing to drop them silently")
    if rec.event_time is not None and rec.event_time != rec.valid_time:
        raise TemporalError("the bitemporal store has no event_time distinct from valid_time")
    if rec.valid_time is None or rec.known_time is None:
        raise TemporalError("a bitemporal row needs valid_time and known_time")
    if rec.available_time is not None and rec.available_time != rec.known_time:
        raise TemporalError("the bitemporal store has no separate availability: available_time must equal known_time")
    out = {"valid_time": rec.valid_time, "known_time": rec.known_time}
    if rec.revision_id is not None:
        out["revision"] = rec.revision_id
    return out


def bitemporal_records(store, series: str, entity: str | None, known_at, point_observation: bool = False) -> list[TemporalRecord]:
    """Every revision of ``series`` known at ``known_at`` as records (read-only: ``BitemporalStore.all_revisions``), in the store's order ``entity, valid_time, known_time, id``. Pair with
    :func:`src.dataplatform.temporal.as_of` (``key`` = ``valid_time``) to reproduce ``BitemporalStore.as_of`` through the contract."""
    frame = store.all_revisions(series, entity, known_at)
    return [from_bitemporal_row(r, point_observation) for r in frame.to_dict("records")]


# ------------------------------------------------------------------------------------------------------------------ strict boundary for the revision store (owner directive Part B item 6)
NO_RECEIPT_PLACEHOLDER = "1970-01-01T00:00:00.000Z"
"""The fixed instant written as ``retrieved_at`` when no receipt time is known (the raw store requires one). Always accompanied by ``params['receipt_recorded'] = False``; never a receipt time."""


class _NoReceiptRaw:
    """A delegating view of a raw store whose ``put`` marks the fetch record ``receipt_recorded=false`` (additive; the wrapped store is untouched)."""

    def __init__(self, raw):
        object.__setattr__(self, "_raw", raw)

    def put(self, body, **kw):
        kw["params"] = {**(kw.get("params") or {}), "receipt_recorded": False}
        return self._raw.put(body, **kw)

    def __getattr__(self, name):
        return getattr(self._raw, name)


def _without_receipt(store):
    import copy

    view = copy.copy(store)
    view.raw = _NoReceiptRaw(store.raw)
    return view


def strict_append(store, series: str, valid_time, known_time, value, *, source: str = "", received_at=None, tz_policy=None):
    """``RevisionStore.append`` for a STRICT research boundary: every time is first made an aware UTC nanosecond instant by :func:`src.dataplatform.temporal_v2.to_utc_ns`, which REJECTS a naive time
    (the store itself still reads a naive clock time as UTC, its legacy behaviour, unchanged) unless the provider declared a :class:`~src.dataplatform.temporal_v2.TimezonePolicy` (DST fold and gap are
    rejected unless the policy disambiguates). A time that is not an instant is a ``TemporalError`` before the store is touched; the store's own refusals (sub-millisecond, order) still apply. Without ``received_at`` the receipt time is recorded as NOT RECORDED (never as known_time)."""
    from ..dataplatform.temporal_v2 import to_utc_ns

    def z(x, name):
        return to_utc_ns(x, name, policy=tz_policy).isoformat()

    # No ``received_at``: the receipt time stays MISSING. The store's own default (retrieved_at := known_time) would FABRICATE one and is never used by this strict path. The raw store requires a
    # retrieved_at, so a view of the store whose raw layer writes the fixed placeholder instant NO_RECEIPT_PLACEHOLDER with the explicit marker ``receipt_recorded=false`` in the fetch record's params is
    # used (the verified RevisionStore is not modified); the placeholder is NOT a receipt time and the revision body and chain hashes are identical to a normal append.
    if received_at is None:
        return _without_receipt(store).append(series, z(valid_time, "valid_time"), z(known_time, "known_time"), value, source=source, received_at=NO_RECEIPT_PLACEHOLDER)
    return store.append(series, z(valid_time, "valid_time"), z(known_time, "known_time"), value, source=source, received_at=z(received_at, "received_at"))


# ------------------------------------------------------------------------------------------------------------------ vintage derived from the store read (P24.08.01)
READ_MODES = ("point_in_time", "as_of", "first_release", "latest_vintage")


class VintageReceipt(dict):
    """What a store READ actually did, as a plain mapping ``{"vintage", "series", "known_at", "rows"}`` produced by :func:`read_revisions` (the caller does not type the vintage name: the function that performs
    the read does). An unsealed value like every in-process record here: a hand-built one is possible, so a receipt is evidence of provenance in the same sense as a manifest label, not a security boundary."""


def read_revisions(store, mode: str, *, series: str | None = None, known_at=None, valid_from=None, valid_to=None, tz_policy=None, dataset_hash: str | None = None) -> tuple:
    """``(revisions, VintageReceipt)`` of a read of a :class:`~src.dataplatform.revisions.RevisionStore`; the vintage label of the receipt follows from the READ made, never from the caller's description:

    * ``point_in_time``: every value as known at ``known_at``, the DECISION time (``known_at`` required): ``store.as_of(known_at)``;
    * ``as_of``: the vintage known at one stated date (``known_at`` required) used for a whole sample: also ``store.as_of`` but labelled as a fixed-date vintage;
    * ``first_release``: revision 0 of each value (``known_at`` optional);
    ``dataset_hash`` (optional) binds the receipt to the identity of the dataset built from this read; a manifest then refuses the receipt for any other dataset input.
    * ``latest_vintage``: ``store.latest()``, the current values read with hindsight (``known_at`` must not be given: it would be ignored)."""
    from ..dataplatform.temporal_v2 import to_utc_ns

    if mode not in READ_MODES:
        raise TemporalError(f"mode must be one of {READ_MODES}, got {mode!r}")
    if tz_policy is None:                                                                  # the strict READ gate; an explicit tz_policy is the documented legacy / zone choice
        if known_at is not None:
            refuse_naive_clock_time(known_at, "known_at", TemporalError)
        if valid_from is not None:
            refuse_naive_clock_time(valid_from, "valid_from", TemporalError)
        if valid_to is not None:
            refuse_naive_clock_time(valid_to, "valid_to", TemporalError)
    ka = None if known_at is None else to_utc_ns(known_at, "known_at", policy=tz_policy).isoformat()
    if mode in ("point_in_time", "as_of"):
        if ka is None:
            raise TemporalError(f"a {mode} read needs known_at (the decision time or the vintage date)")
        rows = store.as_of(ka, series, valid_from, valid_to)
    elif mode == "first_release":
        rows = store.first_release(series, ka)
    else:
        if ka is not None:
            raise TemporalError("a latest_vintage read has no known_at (the current values are read whatever was known when): give none")
        rows = store.latest(series)
    if dataset_hash is not None and (not isinstance(dataset_hash, str) or not dataset_hash.startswith(("dataset-v2:", "dataset-v3:"))):
        raise TemporalError(f"dataset_hash is a dataset-v2 / dataset-v3 identity of the frame built from this read, got {dataset_hash!r}")
    return rows, VintageReceipt(vintage=mode, series=series, known_at=ka, rows=len(rows), dataset_hash=dataset_hash)
