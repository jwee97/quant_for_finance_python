"""Append-only revision chains with as-of retrieval (PHASE_II P24.02.02, P24.08.01; ADR-0002).

A *series* (for example one bar series of one provider) holds, for every ``valid_time`` (the period or instant a value describes), a CHAIN of revisions. A revision is a new record with its own
``known_time`` (the first instant a user of the source could know that value); the earlier records are never touched. ``as_of(known_at)`` returns, per ``(series, valid_time)``, the latest revision whose
``known_time <= known_at``: the first release stays queryable at every earlier ``known_at`` and a revision is invisible until its own ``known_time`` (real-time data discipline, Croushore & Stark 2001).
Ties (two revisions with the same ``known_time``) go to the later append, as in :class:`src.research.datalayer.BitemporalStore`.

Storage. Every revision is ONE immutable object of the write-once raw store (:mod:`src.dataplatform.rawstore`): the body is canonical JSON (series, valid_time, known_time, seq, ``prev`` = SHA-256 of the previous
body in the chain, value), stored under its SHA-256, with one fetch record that carries the temporal facts. The ``prev`` link makes the chain tamper-evident: a record changed, removed or inserted in the middle
breaks the next record's link, and :meth:`RevisionStore.audit` reports it (it also runs the raw-store audit). The store is tamper-EVIDENT, not tamper-proof; truncation of the newest records of a chain together with
their fetch records is only detectable against a ``head_digest()`` kept elsewhere (``audit(expected_head=...)``).

Rules.
* ``known_time >= valid_time`` (as in the bitemporal store: a value cannot be known before the instant it describes; a forecast is a different series).
* ``known_time`` never precedes the latest ``known_time`` already in the chain: a back-dated revision would silently change what an earlier ``as_of`` returned. A back-dated correction is a new revision with the
  time it became known, and ``ingestion`` order is the sequence.
* Appending the same value with the same ``known_time`` as the chain head is idempotent (no new record).
* Non-finite numbers are refused (a missing value is ``None``).
* Timestamps are ISO strings parsed with :mod:`src.utils.timeparse`, to the MILLISECOND (finer input is refused, not truncated). They are plain strings today; ``src.dataplatform.temporal`` (assignment T) will supply the
  canonical eight-timestamp contract, and ``Revision.valid_time`` / ``known_time`` map onto its ``valid_time`` / ``known_time`` fields, ``received_at`` onto ``receipt_time``, so the adoption is a change in the
  two ``_stamp`` / ``_fmt`` helpers.
* Concurrent appends (threads and processes on one host) are serialised by an in-process lock plus an ``flock`` on a sibling lock file (``<root>.revisions.lock``; the lock is not inside the raw store because the raw
  audit treats unknown files as strays). Each record is written with the raw store's exclusive-link primitive (atomic); the fetch record is the commit point.

MarketStore. ``capture_market_bars`` records the effect of a ``MarketStore.upsert_bars`` overwrite WITHOUT editing ``MarketStore`` (ADR-0002, OD-02): it reads the bars (and their ``fetched_at``) before and after
the call through read-only access and appends the values that differ as revisions, so after a re-download whose close differs both values exist. This covers the parallel store only: ``bars`` itself still
overwrites (a MarketStore migration is a separate, owner-approved step), so P24.02.02 is NOT complete.

Cost: every read loads and re-verifies the whole chain set of the dataset (O(records)); a bulk load should use :meth:`RevisionStore.append_many`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import sqlite3
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib import parse

import pandas as pd

from ..utils.timeparse import as_datetime_index, parse_time, refuse_naive_clock_time
from . import registry
from .rawstore import RawStore, RawStoreError, sha256_hex

SCHEMA = 1
SCHEME = "revisions://"
MANIFEST_SCHEMA = 1


class RevisionError(ValueError):
    """A request the revision store refuses (bad time, order, value, unknown series)."""


class RevisionCorruption(RevisionError):
    """A stored revision or chain no longer matches its hash, link or fetch record."""


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _stamp(x, name: str) -> pd.Timestamp:
    t = parse_time(x, name, RevisionError)
    if t != t.floor("ms"):
        raise RevisionError(f"{name} has sub-millisecond precision: refused (it would be truncated and could reorder revisions)")
    return t


def _fmt(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _check_value(v, depth: int = 0):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if not math.isfinite(v):
            raise RevisionError("a non-finite value is stored as None (missing), never as inf or NaN")
        return v
    if isinstance(v, dict) and depth == 0:
        for k in v:
            if not isinstance(k, str):
                raise RevisionError("a structured value has string keys")
        return {k: _check_value(x, 1) for k, x in v.items()}
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return _check_value(v.item(), depth)
    except ImportError:            # pragma: no cover
        pass
    raise RevisionError(f"a value is None, a bool, a number, a string or a flat dict of those, not {type(v).__name__}")


@dataclass(frozen=True)
class Revision:
    provider: str
    dataset: str
    series: str
    valid_time: str
    known_time: str
    seq: int
    prev: str | None
    value: object
    source: str
    body_sha256: str
    fetch_id: str

    def __post_init__(self) -> None:                                      # built from a stored body: a stored time that is not an instant is refused here (RevisionError; _check_body reports it as corruption)
        _stamp(self.valid_time, "valid_time")
        _stamp(self.known_time, "known_time")

    @property
    def revision(self) -> int:
        """0 = first release."""
        return self.seq


_PROCESS_LOCKS: dict[str, threading.RLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()


class RevisionStore:
    """``RevisionStore(root, provider, dataset)``: revision chains of one registry dataset stored in the raw store at ``root``."""

    def __init__(self, root, provider: str, dataset: str):
        self.row = registry.get(provider, dataset)                       # unknown provider/dataset refused (RegistryError)
        self.provider, self.dataset = provider, dataset
        self.root = Path(root)
        self.raw = RawStore(self.root)
        self._lockfile = self.root.parent / f".{self.root.name}.revisions.lock"
        with _PROCESS_LOCKS_GUARD:
            self._tlock = _PROCESS_LOCKS.setdefault(str(self.root.resolve()), threading.RLock())

    # ------------------------------------------------------------------------------------------------------------------ locking
    def _locked(self):
        store = self

        class _Ctx:
            def __enter__(self_):
                store._tlock.acquire()
                store.root.parent.mkdir(parents=True, exist_ok=True)
                self_.fh = open(store._lockfile, "a+")
                fcntl.flock(self_.fh, fcntl.LOCK_EX)
                return store

            def __exit__(self_, *exc):
                try:
                    fcntl.flock(self_.fh, fcntl.LOCK_UN)
                finally:
                    self_.fh.close()
                    store._tlock.release()
        return _Ctx()

    # ------------------------------------------------------------------------------------------------------------------ load
    def _endpoint(self, series: str) -> str:
        return f"{SCHEME}{self.dataset}/{parse.quote(series, safe='')}"

    def _load(self) -> dict[tuple, list[Revision]]:
        """Every chain of this dataset, re-verified (hashes, links, record/body agreement). Raises :class:`RevisionCorruption`."""
        chains: dict[tuple, list[Revision]] = defaultdict(list)
        try:
            records = self.raw.records(self.provider, self.dataset)
        except RawStoreError as error:
            raise RevisionCorruption(str(error)) from error
        for rec in records:
            if not rec.endpoint.startswith(SCHEME):
                continue
            try:
                body = json.loads(self.raw.get(rec.sha256).decode("utf-8"))
            except (RawStoreError, ValueError) as error:
                raise RevisionCorruption(f"revision object {rec.sha256}: {error}") from error
            rev = self._check_body(body, rec.sha256, rec.fetch_id, rec.params, rec.temporal or {})
            chains[(rev.series, rev.valid_time)].append(rev)
        for key, revs in chains.items():
            revs.sort(key=lambda r: r.seq)
            self._check_chain(key, revs)
        return chains

    def _check_body(self, body: dict, sha: str, fetch_id: str, params: dict, temporal: dict) -> Revision:
        need = {"schema", "kind", "provider", "dataset", "series", "valid_time", "known_time", "seq", "prev", "value", "source"}
        if not isinstance(body, dict) or set(body) != need or body["kind"] != "revision" or body["schema"] != SCHEMA:
            raise RevisionCorruption(f"object {sha} is not a revision record of schema {SCHEMA}")
        if body["provider"] != self.provider or body["dataset"] != self.dataset:
            raise RevisionCorruption(f"object {sha} belongs to another dataset")
        stored_series = RawStore._redact_params({"series": body["series"]}, [])["series"] if isinstance(body["series"], str) else body["series"]      # the fetch record holds the REDACTED spelling of a name that looks like a credential ('token=x'); the body keeps it exactly
        if params.get("series") != stored_series or params.get("valid_time") != body["valid_time"] or params.get("seq") != body["seq"]:
            raise RevisionCorruption(f"fetch record {fetch_id} disagrees with its revision body")
        if temporal.get("valid_time") != body["valid_time"] or temporal.get("known_time") != body["known_time"] or temporal.get("revision") != body["seq"]:
            raise RevisionCorruption(f"fetch record {fetch_id} carries other times than its revision body")
        try:
            return Revision(body["provider"], body["dataset"], body["series"], body["valid_time"], body["known_time"], body["seq"], body["prev"], body["value"], body["source"], sha, fetch_id)
        except RevisionCorruption:
            raise
        except RevisionError as error:
            raise RevisionCorruption(f"object {sha} carries a time that is not an instant: {error}") from error

    @staticmethod
    def _check_chain(key: tuple, revs: list[Revision]) -> None:
        for i, r in enumerate(revs):
            if r.seq != i:
                raise RevisionCorruption(f"chain {key}: sequence {i} is missing or duplicated (found {r.seq})")
            if r.prev != (revs[i - 1].body_sha256 if i else None):
                raise RevisionCorruption(f"chain {key}: record {i} does not link to record {i - 1} (a record was changed, removed or inserted)")
            if i and _stamp(r.known_time, "known_time") < _stamp(revs[i - 1].known_time, "known_time"):
                raise RevisionCorruption(f"chain {key}: known_time goes backwards at record {i}")
            if _stamp(r.known_time, "known_time") < _stamp(r.valid_time, "valid_time"):
                raise RevisionCorruption(f"chain {key}: record {i} is known before it is valid")

    # ------------------------------------------------------------------------------------------------------------------ append
    def _append_locked(self, chains, series, valid_time, known_time, value, source, received_at) -> Revision:
        if not isinstance(series, str) or not series:
            raise RevisionError("series is a non-empty string")
        vt, kt = _stamp(valid_time, "valid_time"), _stamp(known_time, "known_time")
        if kt < vt:
            raise RevisionError(f"known_time {_fmt(kt)} precedes valid_time {_fmt(vt)}: a value cannot be known before the instant it describes")
        value = _check_value(value)
        key = (series, _fmt(vt))
        chain = chains[key]
        if chain:
            head = chain[-1]
            if kt < _stamp(head.known_time, "known_time"):
                raise RevisionError(f"known_time {_fmt(kt)} precedes the chain's latest known_time {head.known_time}: a back-dated revision would change what an earlier as_of returned; give the time it became known")
            if _fmt(kt) == head.known_time and _canon(value) == _canon(head.value):
                return head                                                   # idempotent
        seq = len(chain)
        body = {"schema": SCHEMA, "kind": "revision", "provider": self.provider, "dataset": self.dataset, "series": series, "valid_time": _fmt(vt), "known_time": _fmt(kt), "seq": seq,
                "prev": chain[-1].body_sha256 if chain else None, "value": value, "source": str(source)}
        raw = _canon(body).encode("utf-8")
        recv = _stamp(received_at, "received_at") if received_at is not None else kt
        rec = self.raw.put(raw, provider=self.provider, dataset=self.dataset, endpoint=self._endpoint(series), retrieved_at=_fmt(recv), params={"series": series, "valid_time": _fmt(vt), "seq": seq},
                           content_type="application/json", temporal={"valid_time": _fmt(vt), "known_time": _fmt(kt), "revision": seq})
        rev = Revision(self.provider, self.dataset, series, _fmt(vt), _fmt(kt), seq, body["prev"], value, str(source), rec.sha256, rec.fetch_id)
        chain.append(rev)
        return rev

    def append(self, series: str, valid_time, known_time, value, source: str = "", received_at=None, naive_clock: str = "refuse") -> Revision:
        """Append one revision. ``received_at`` (the raw store's retrieved_at) defaults to ``known_time``; the store never reads the wall clock."""
        return self.append_many([(series, valid_time, known_time, value)], source=source, received_at=received_at, naive_clock=naive_clock)[0]

    def append_many(self, items, source: str = "", received_at=None, naive_clock: str = "refuse") -> list[Revision]:
        """Append ``(series, valid_time, known_time, value)`` tuples under one lock and one load, in order. Atomic per record, not per batch (a failure leaves the earlier records committed; they are valid revisions)."""
        if naive_clock not in ("refuse", "utc"):
            raise RevisionError("naive_clock must be 'refuse' or 'utc'")
        items = list(items)
        if naive_clock == "refuse":                                                    # the strict scalar-time gate: a zone-less clock time is not an instant (legacy: naive_clock='utc')
            for _s, _v, _k, _val in items:
                for _n, _x in (("valid_time", _v), ("known_time", _k)):
                    refuse_naive_clock_time(_x, _n, RevisionError)
            refuse_naive_clock_time(received_at, "received_at", RevisionError)
        with self._locked():
            chains = self._load()
            return [self._append_locked(chains, s, v, k, val, source, received_at) for s, v, k, val in items]

    # ------------------------------------------------------------------------------------------------------------------ read
    def chains(self) -> dict[tuple, list[Revision]]:
        """``{(series, valid_time): [revision 0, 1, ...]}`` (verified)."""
        with self._locked():
            return dict(self._load())

    def series(self) -> list[str]:
        return sorted({k[0] for k in self.chains()})

    @staticmethod
    def _gate_reads(naive_clock: str, **times) -> None:
        """The strict read gate: a zone-less clock time is not an instant (``naive_clock='utc'`` is the explicit legacy policy)."""
        if naive_clock not in ("refuse", "utc"):
            raise RevisionError("naive_clock must be 'refuse' or 'utc'")
        if naive_clock == "refuse":
            for n, v in times.items():
                if v is not None:
                    refuse_naive_clock_time(v, n, RevisionError)

    def as_of(self, known_at, series: str | None = None, valid_from=None, valid_to=None, naive_clock: str = "refuse") -> list[Revision]:
        """Per ``(series, valid_time)`` the latest revision with ``known_time <= known_at`` (inclusive), ordered by series then valid_time. Nothing known later is visible."""
        self._gate_reads(naive_clock, known_at=known_at, valid_from=valid_from, valid_to=valid_to)
        ka = _fmt(_stamp(known_at, "known_at"))
        lo = _fmt(_stamp(valid_from, "valid_from")) if valid_from is not None else None
        hi = _fmt(_stamp(valid_to, "valid_to")) if valid_to is not None else None
        out = []
        for (s, v), revs in sorted(self.chains().items()):
            if (series is not None and s != series) or (lo is not None and v < lo) or (hi is not None and v > hi):
                continue
            known = [r for r in revs if r.known_time <= ka]
            if known:
                out.append(known[-1])
        return out

    def first_release(self, series: str | None = None, known_at=None, naive_clock: str = "refuse") -> list[Revision]:
        """Revision 0 of every chain; with ``known_at``, only those already known then. The vintage a real-time user saw first."""
        self._gate_reads(naive_clock, known_at=known_at)
        ka = _fmt(_stamp(known_at, "known_at")) if known_at is not None else None
        return [revs[0] for (s, _), revs in sorted(self.chains().items()) if (series is None or s == series) and (ka is None or revs[0].known_time <= ka)]

    def latest(self, series: str | None = None) -> list[Revision]:
        """The newest revision of every chain (the 'revised-data' view: using it for a model is look-ahead unless the decision time is after every known_time)."""
        return [revs[-1] for (s, _), revs in sorted(self.chains().items()) if series is None or s == series]

    def history(self, series: str, valid_time, naive_clock: str = "refuse") -> list[Revision]:
        """Every revision of one value, oldest first."""
        self._gate_reads(naive_clock, valid_time=valid_time)
        return list(self.chains().get((series, _fmt(_stamp(valid_time, "valid_time"))), []))

    def count(self) -> int:
        return sum(len(v) for v in self.chains().values())

    @staticmethod
    def to_frame(revisions: list[Revision]) -> pd.DataFrame:
        """Columns ``series, valid_time, known_time, revision`` and ``value`` (scalar values) or one column per key (flat dict values).
        A value key that equals a metadata column name (``series``, ``valid_time``, ``known_time``, ``revision``) is NEVER allowed to overwrite the metadata: its column is named ``value.<key>`` instead
        (stored data stays readable and nothing is refused at append; the metadata columns keep their meaning)."""
        rows = []
        for r in revisions:
            base = {"series": r.series, "valid_time": r.valid_time, "known_time": r.known_time, "revision": r.seq}
            if isinstance(r.value, dict):
                row = dict(base)
                for k, v in r.value.items():
                    name = f"value.{k}" if k in base else k
                    if name in row:
                        raise ValueError(f"value key {k!r} collides with the column {name!r}")
                    row[name] = v
                rows.append(row)
            else:
                rows.append({**base, "value": r.value})
        df = pd.DataFrame(rows, columns=None if rows else ["series", "valid_time", "known_time", "revision", "value"])
        for c in ("valid_time", "known_time"):
            if c in df:
                df[c] = as_datetime_index(df[c], what=c, naive=True)
        return df

    # ------------------------------------------------------------------------------------------------------------------ integrity
    def head_digest(self) -> str:
        """A digest of every record of this dataset (series, valid_time, seq, body hash). Keep it elsewhere to detect truncation of the newest records."""
        lines = sorted(f"{r.series}|{r.valid_time}|{r.seq}|{r.body_sha256}" for revs in self.chains().values() for r in revs)
        return sha256_hex(("\n".join(lines) + f"\n#{len(lines)}").encode())

    def audit(self, expected_head: str | None = None) -> dict:
        """Read-only. The raw-store audit plus, for this dataset's revisions: record/body agreement, contiguous sequence, ``prev`` links, monotone known_time, known >= valid, and a revision object without a fetch
        record (a deleted or uncommitted record). With ``expected_head`` also compares :meth:`head_digest`."""
        raw = self.raw.audit()
        problems = list(raw["problems"])

        def bad(kind: str, detail: str) -> None:
            problems.append({"kind": kind, "path": "", "detail": detail})
        chains: dict[tuple, list[Revision]] = defaultdict(list)
        committed = set()
        fdir = self.root / "fetches"
        for p in sorted(fdir.glob("*.json")) if fdir.is_dir() else []:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue                                                    # the raw audit reports it
            if data.get("provider") != self.provider or data.get("dataset") != self.dataset or not str(data.get("endpoint", "")).startswith(SCHEME):
                continue
            committed.add(data.get("sha256"))
            try:
                body = json.loads(self.raw.get(data["sha256"]).decode("utf-8"))
                rev = self._check_body(body, data["sha256"], data["fetch_id"], data.get("params", {}), data.get("temporal") or {})
            except (RawStoreError, ValueError, KeyError, UnicodeDecodeError, RevisionCorruption) as error:
                bad("revision_record_corrupt", f"{p.name}: {error}")
                continue
            chains[(rev.series, rev.valid_time)].append(rev)
        for key, revs in sorted(chains.items()):
            revs.sort(key=lambda r: r.seq)
            try:
                self._check_chain(key, revs)
            except RevisionCorruption as error:
                bad("revision_chain_broken", str(error))
        odir = self.root / "objects"
        for p in sorted(odir.rglob("*")) if odir.is_dir() else []:
            if p.is_file() and p.name not in committed and len(p.name) == 64:
                try:
                    body = json.loads(p.read_bytes().decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(body, dict) and body.get("kind") == "revision" and body.get("provider") == self.provider and body.get("dataset") == self.dataset and sha256_hex(p.read_bytes()) == p.name:
                    bad("revision_record_missing", f"revision object {p.name} (series {body.get('series')!r}, seq {body.get('seq')}) has no fetch record: a deleted record or an uncommitted append")
        head_lines = sorted(f"{r.series}|{r.valid_time}|{r.seq}|{r.body_sha256}" for revs in chains.values() for r in revs)
        head = sha256_hex(("\n".join(head_lines) + f"\n#{len(head_lines)}").encode())
        if expected_head is not None and expected_head != head:
            bad("head_mismatch", "the stored revisions no longer match the head digest recorded earlier (records were removed or added)")
        errors = [p for p in problems if p["kind"] != "orphan_object"]                     # a raw orphan is not an error by itself; an orphan that is a revision body is reported as revision_record_missing
        return {"root": str(self.root), "provider": self.provider, "dataset": self.dataset, "records": sum(len(v) for v in chains.values()), "chains": len(chains), "problems": problems,
                "ok": not errors, "errors": len(errors), "head_digest": head}

    # ------------------------------------------------------------------------------------------------------------------ parquet
    def export_parquet(self, path) -> dict:
        """Write EVERY revision (the full log, superseded ones included) to ``path`` (Parquet via pyarrow) and ``path + '.manifest.json'`` (schema version, columns, row count, head digest, SHA-256 of the file).
        Refused unless the dataset's licence permits redistribution (the central gate; unknown is denied). Columns: ``series, valid_time, known_time, seq, prev, body_sha256, source, value_json`` plus ``v.<key>`` for the numeric
        keys of dict values (the union over all records, null where absent: schema evolution is additive, an older file stays readable)."""
        registry.licence_gate("redistribution", self.provider, self.dataset)
        import pyarrow as pa
        import pyarrow.parquet as pq
        revs = sorted((r for revs in self.chains().values() for r in revs), key=lambda r: (r.series, r.valid_time, r.seq))
        keys = sorted({k for r in revs if isinstance(r.value, dict) for k, v in r.value.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        cols = {"series": [r.series for r in revs], "valid_time": [r.valid_time for r in revs], "known_time": [r.known_time for r in revs], "seq": [r.seq for r in revs],
                "prev": [r.prev for r in revs], "body_sha256": [r.body_sha256 for r in revs], "source": [r.source for r in revs], "value_json": [_canon(r.value) for r in revs]}
        for k in keys:
            cols[f"v.{k}"] = [float(r.value[k]) if isinstance(r.value, dict) and isinstance(r.value.get(k), (int, float)) and not isinstance(r.value.get(k), bool) else None for r in revs]
        table = pa.table(cols)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
        manifest = {"schema": MANIFEST_SCHEMA, "provider": self.provider, "dataset": self.dataset, "rows": len(revs), "columns": list(cols), "head_digest": self.head_digest(),
                    "file_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
        Path(str(out) + ".manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        return manifest


def read_parquet(path) -> pd.DataFrame:
    """Read an export, verifying the manifest checksum first (``RevisionCorruption`` on a mismatch or a missing manifest)."""
    p = Path(path)
    mp = Path(str(p) + ".manifest.json")
    if not mp.is_file():
        raise RevisionCorruption("no manifest next to the Parquet file")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if hashlib.sha256(p.read_bytes()).hexdigest() != manifest.get("file_sha256"):
        raise RevisionCorruption("the Parquet file no longer matches its manifest checksum")
    import pyarrow.parquet as pq
    df = pq.read_table(p).to_pandas()
    if len(df) != manifest["rows"]:
        raise RevisionCorruption("row count differs from the manifest")
    return df


# ---------------------------------------------------------------------------------------------------------------------- MarketStore adapter (no MarketStore edit)
BAR_COLUMNS = ("open", "high", "low", "close", "volume", "vwap", "transactions", "settlement_price")


def bar_series_key(key: tuple) -> str:
    """The series string of a MarketStore key ``(provider, asset_class, symbol, timespan, multiplier, adjusted)``."""
    provider, asset_class, symbol, timespan, multiplier, adjusted = key
    return f"{provider}/{asset_class}/{symbol}/{timespan}/{int(multiplier)}/{int(bool(adjusted))}"


def _read_bars_with_fetch(store, key: tuple) -> dict[str, tuple[dict, str]]:
    """``{ts: (values, fetched_at)}`` read from the MarketStore database through a read-only connection (nothing is written)."""
    uri = f"file:{store.path}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        rows = con.execute(f"SELECT ts, {', '.join(BAR_COLUMNS)}, fetched_at FROM bars WHERE provider=? AND asset_class=? AND symbol=? AND timespan=? AND multiplier=? AND adjusted=? ORDER BY ts", key).fetchall()
    finally:
        con.close()
    return {r[0]: ({c: (None if v is None else float(v)) for c, v in zip(BAR_COLUMNS, r[1:-1])}, r[-1]) for r in rows}


def sync_market_bars(revisions: RevisionStore, store, key: tuple, source: str = "marketstore") -> dict:
    """Append to the chains every MarketStore bar of ``key`` whose stored values differ from the chain head (a new bar is a first release). The known time of a value is the bar's ``fetched_at``."""
    series = bar_series_key(key)
    items = []
    current = revisions.chains()
    for ts, (vals, fetched) in _read_bars_with_fetch(store, key).items():
        vt = _fmt(_stamp(ts, "bar ts"))
        chain = current.get((series, vt))
        if chain and _canon(chain[-1].value) == _canon(vals):
            continue
        items.append((series, ts, fetched, vals))
    appended = revisions.append_many(items, source=source) if items else []
    return {"series": series, "appended": len(appended), "first_releases": sum(1 for r in appended if r.seq == 0), "revisions": sum(1 for r in appended if r.seq > 0)}


def capture_market_bars(revisions: RevisionStore, store, key: tuple, frame: pd.DataFrame, **upsert_kwargs) -> dict:
    """``store.upsert_bars(key, frame, ...)`` unchanged, with its overwrite CAPTURED: bars already in the MarketStore are first recorded as they stand (their own ``fetched_at`` as known time), then the upsert runs,
    then the changed values are recorded with the new ``fetched_at``. Afterwards the chain holds both the old and the new value of a revised bar. ``store`` is a ``marketdata.storage.MarketStore`` (duck typed: no
    import of ``marketdata`` here, ADR-0008)."""
    before = sync_market_bars(revisions, store, key, source="marketstore:before")
    result = store.upsert_bars(key, frame, **upsert_kwargs)
    after = sync_market_bars(revisions, store, key, source="marketstore:upsert")
    return {"upsert": result, "baseline_recorded": before["appended"], "revisions_recorded": after["revisions"], "first_releases_recorded": after["first_releases"]}
