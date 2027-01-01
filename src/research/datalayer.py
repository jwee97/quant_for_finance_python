"""The research data layer (MASTER_SPEC section 5.1): bitemporal storage, immutable dataset versions, a feature store, reproducible manifests, point-in-time corporate-action adjustment, delisting treatment,
cross-market as-of alignment and a data-quality score.

It adds only what the platform lacked and builds on what it kept: content hashes come from ``ml.provenance.frame_hash``, the checks behind the quality score from ``data.health.check_series``, the
``DataSnapshot`` view from ``research.contracts``. Nothing here fetches data.

Two times, never one. ``valid_time`` is the instant a value describes (a period end, a trade time); ``known_time`` is the first instant anyone could have used it. A restatement is a NEW row with the same
``valid_time`` and a later ``known_time``; nothing is updated or deleted (SQLite triggers refuse it), so a question asked "as known at T" has one answer forever.

Corporate-action adjustment convention (stated, not hidden): a split of ``s`` new shares per old one divides earlier prices by ``s``; a cash dividend ``D`` per post-split share with ex-date close ``P_ex`` is
treated as reinvested at that close, so earlier prices are multiplied by ``P_ex / (P_ex + D)``. With this convention the adjusted return across the ex-date equals the total return ``s (P_ex + D) / P_prev - 1``
exactly (tested), which is the property a research backtest needs; vendors that use ``1 - D / P_prev`` differ. The adjustment of a date depends on actions after it, so ``adjust_prices(..., known_at=T)`` uses
only actions with an ex-date (and, when recorded, a record time) up to ``T``: the series a researcher could have computed on ``T``, not the one computed today.
"""

from __future__ import annotations

import hashlib
import threading
import re
import json
import os
import sqlite3
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..ml.provenance import canon, frame_hash
from ..utils import timeparse as _tp
from src.utils.numeric import MAX_DIVIDEND_PER_SHARE, MAX_SPLIT_RATIO, finite_number
from src.utils.timeparse import as_datetime, format_time


MAX_QUALITY_SPAN_YEARS = 100
QUALITY_SECONDS_PER_YEAR = 0.0045          # measured: quality_score with a first date in 1900 (120 years of span) took 0.56 s, one in year 1 took 9.2 s (2020 years), on the development machine


class DataLayerError(ValueError):
    """A request that would break point-in-time or immutability rules."""


def _stamp(t, name: str = "timestamp") -> pd.Timestamp:
    """A naive-UTC timestamp through the shared primitive (:func:`src.utils.timeparse.parse_time`): numbers (a yyyymmdd integer would become an instant in 1970), booleans, 'now'/'today'-like words (they read the wall
    clock) and unparseable values are refused with :class:`DataLayerError`; np.str_ is accepted."""
    return _tp.parse_time(t, name, DataLayerError)


NAIVE_CLOCK_POLICIES = ("refuse", "utc")


def refuse_zoneless_known(t, name: str = "known_time", policy: str = "refuse"):
    """The strict boundary of the knowledge-time arguments of the stores (``append``, ``put``, ``commit``, ``PitUniverse.record``): a zone-less clock time in ANY representation (text, pd.Timestamp, datetime, numpy datetime64) is refused, because reading it as UTC can make a
    datum look known hours earlier than it was (the owner directive on ambiguous naive timestamps). A date-only text, a text with an explicit zone and a pandas/datetime object are unchanged (an object follows the repository's
    documented naive-UTC convention; it cannot be told apart from an internally produced stamp). One shared helper for every store. ``policy='utc'`` is the explicit, documented legacy policy: a zone-less text is read as UTC (a store opts in with ``naive_clock='utc'``)."""
    if policy not in NAIVE_CLOCK_POLICIES:
        raise DataLayerError(f"naive_clock must be one of {NAIVE_CLOCK_POLICIES}, got {policy!r}")
    return _tp.refuse_naive_clock_time(t, name, DataLayerError) if policy == "refuse" else t


def _utc(t) -> pd.Timestamp:
    t = _stamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(t, ceil: bool = False) -> str:
    """ISO text to the MILLISECOND (the stored form, kept so existing databases still sort). Default: truncate (a QUERY instant never moves later). ``ceil=True`` rounds UP: a ``known_time`` is stored at the next
    millisecond, so a fact known 0.9 ms after a query instant is never returned for it (the sub-millisecond order is conservative: knowledge is dated at most 1 ms late, never early)."""
    u = _utc(t)
    try:
        return format_time(u.ceil("ms") if ceil else u)[:-3] + "Z"
    except (OverflowError, pd.errors.OutOfBoundsDatetime):                                  # within a millisecond of the last representable instant (2262-04-11): rounding up would leave the range
        raise DataLayerError(f"{u} is too close to the end of the representable time range (2262-04-11) to be stored at millisecond precision") from None


# ------------------------------------------------------------------------------------------------------------------ bitemporal store
class BitemporalStore:
    """Append-only (valid_time, known_time) observations in SQLite. ``path=None`` keeps it in memory."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS obs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        series TEXT NOT NULL, entity TEXT NOT NULL,
        valid_time TEXT NOT NULL, known_time TEXT NOT NULL,
        value REAL, source TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT '');
    CREATE INDEX IF NOT EXISTS obs_key ON obs(series, entity, valid_time, known_time);
    CREATE TRIGGER IF NOT EXISTS obs_no_update BEFORE UPDATE ON obs BEGIN SELECT RAISE(ABORT, 'obs is append-only'); END;
    CREATE TRIGGER IF NOT EXISTS obs_no_delete BEFORE DELETE ON obs BEGIN SELECT RAISE(ABORT, 'obs is append-only'); END;
    """

    def __init__(self, path: str | Path | None = None, naive_clock: str = "refuse"):
        refuse_zoneless_known(None, "naive_clock", naive_clock)
        self.naive_clock = naive_clock
        self._lock = threading.RLock()
        self._db = sqlite3.connect(":memory:" if path is None else str(path), timeout=self.BUSY_SECONDS, check_same_thread=False)       # one connection shared by threads, every operation serialised by ``self._lock`` (round 21: another thread used to raise a raw ProgrammingError); SQLite waits this long for a lock itself ...
        self._run(lambda: self._db.executescript(self.SCHEMA))
        if path is not None:
            try:
                self._run(lambda: self._db.execute("PRAGMA journal_mode=WAL").fetchone())                         # readers do not block the writer; a file system without WAL keeps the default mode
            except DataLayerError:
                pass

    BUSY_SECONDS = 30.0            # ... and the store retries a lock error with a bounded back-off on top (a busy machine can hold a lock longer than the engine's own wait)
    RETRY_SECONDS = 120.0

    def _run(self, fn):
        """Run one SQLite operation, retrying ``database is locked`` / ``busy`` with an exponential back-off (0.01 s doubling to 1 s) for at most ``RETRY_SECONDS``; then a typed ``DataLayerError``. An append is never
        dropped silently: it either completes or this raises (the caller sees it)."""
        import time
        delay, waited = 0.01, 0.0
        while True:
            try:
                with self._lock:
                    return fn()
            except sqlite3.OperationalError as error:
                msg = str(error).lower()
                if "locked" not in msg and "busy" not in msg:
                    raise
                if waited >= self.RETRY_SECONDS:
                    raise DataLayerError(f"the observation store stayed locked for {self.RETRY_SECONDS:.0f} s ({error}); the write was NOT made") from None
                time.sleep(delay)
                waited += delay
                delay = min(delay * 2.0, 1.0)

    def append(self, series: str, entity: str, valid_time, known_time, value: float | None, source: str = "", note: str = "") -> int:
        """One observation. A value cannot be known before the instant it describes: ``known_time < valid_time`` is refused (a forecast or a scheduled value is a different series, labelled as such)."""
        refuse_zoneless_known(known_time, "known_time", self.naive_clock)
        refuse_zoneless_known(valid_time, "valid_time", self.naive_clock)           # the valid time decides which period a value describes: the same strict gate
        v, k = _utc(valid_time), _utc(known_time)
        if k < v:
            raise DataLayerError(f"known_time {k} precedes valid_time {v}: a value cannot be known before the period it describes ends")
        if value is not None and not np.isfinite(float(value)):
            raise DataLayerError("a non-finite value is stored as None (missing), never as inf or NaN")
        row = (str(series), str(entity), _iso(v), _iso(k, ceil=True), None if value is None else float(value), str(source), str(note))

        def write() -> int:
            try:
                cur = self._db.execute("INSERT INTO obs(series,entity,valid_time,known_time,value,source,note) VALUES (?,?,?,?,?,?,?)", row)
                self._db.commit()
                return int(cur.lastrowid)
            except sqlite3.OperationalError:
                self._db.rollback()                                                                       # a failed attempt leaves no half-open transaction; the retry repeats the whole write
                raise
        return self._run(write)

    def append_frame(self, series: str, frame: pd.DataFrame, source: str = "") -> int:
        """``frame`` has ``entity``, ``valid_time``, ``known_time``, ``value``."""
        need = {"entity", "valid_time", "known_time", "value"} - set(frame.columns)
        if need:
            raise DataLayerError(f"missing columns {sorted(need)}")
        n = 0
        for r in frame.itertuples(index=False):
            self.append(series, r.entity, r.valid_time, r.known_time, None if pd.isna(r.value) else r.value, source)
            n += 1
        return n

    def as_of(self, series: str, entity: str | None, known_at, valid_from=None, valid_to=None) -> pd.DataFrame:
        """For each valid_time, the latest revision known at ``known_at`` (ties on ``known_time`` go to the later insert). Columns ``entity, valid_time, known_time, value, revision`` (0 = first release)."""
        self._gate_reads(known_at=known_at, valid_from=valid_from, valid_to=valid_to)
        q = "SELECT id,entity,valid_time,known_time,value FROM obs WHERE series=? AND known_time<=?"
        args: list = [str(series), _iso(known_at)]
        if entity is not None:
            q += " AND entity=?"
            args.append(str(entity))
        if valid_from is not None:
            q += " AND valid_time>=?"
            args.append(_iso(valid_from))
        if valid_to is not None:
            q += " AND valid_time<=?"
            args.append(_iso(valid_to))
        rows = self._run(lambda: self._db.execute(q + " ORDER BY entity, valid_time, known_time, id", args).fetchall())
        cols = ["entity", "valid_time", "known_time", "value", "revision"]
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(rows, columns=["id", "entity", "valid_time", "known_time", "value"])
        df["revision"] = df.groupby(["entity", "valid_time"]).cumcount()
        last = df.groupby(["entity", "valid_time"], sort=True).tail(1)
        out = last[cols].reset_index(drop=True)
        for c in ("valid_time", "known_time"):
            out[c] = as_datetime(out[c], utc=True)
        return out

    def all_revisions(self, series: str, entity: str | None, known_at) -> pd.DataFrame:
        """EVERY row of a series known at ``known_at`` (superseded revisions are kept, unlike :meth:`as_of`, which keeps the latest one per ``(entity, valid_time)``), ordered by
        ``entity, valid_time, known_time, id``. Columns ``id, entity, valid_time, known_time, value, revision``. A reader that must answer "what was believed on day d" for several
        different ``d`` needs the superseded revisions: a correction recorded later must not erase what was believed earlier."""
        self._gate_reads(known_at=known_at)
        q = "SELECT id,entity,valid_time,known_time,value FROM obs WHERE series=? AND known_time<=?"
        args: list = [str(series), _iso(known_at)]
        if entity is not None:
            q += " AND entity=?"
            args.append(str(entity))
        rows = self._run(lambda: self._db.execute(q + " ORDER BY entity, valid_time, known_time, id", args).fetchall())
        cols = ["id", "entity", "valid_time", "known_time", "value", "revision"]
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(rows, columns=cols[:-1])
        df["revision"] = df.groupby(["entity", "valid_time"]).cumcount()
        for c in ("valid_time", "known_time"):
            df[c] = as_datetime(df[c], utc=True)
        return df[cols]

    def _gate_reads(self, **times) -> None:
        """The strict scalar-time gate for the QUERY instants of a point-in-time read (round 18): a zone-less clock time as ``known_at`` decides which facts are visible, so it leaks look-ahead like a wrong-zone knowledge time of a write. ``naive_clock='utc'`` is the explicit legacy policy."""
        for k, v in times.items():
            if v is not None:
                refuse_zoneless_known(v, k, self.naive_clock)

    def history(self, series: str, entity: str, valid_time) -> pd.DataFrame:
        """Every revision of one value, oldest knowledge first: what was believed, and when."""
        self._gate_reads(valid_time=valid_time)
        rows = self._run(lambda: self._db.execute("SELECT known_time,value,source,note FROM obs WHERE series=? AND entity=? AND valid_time=? ORDER BY known_time,id", (str(series), str(entity), _iso(valid_time))).fetchall())
        out = pd.DataFrame(rows, columns=["known_time", "value", "source", "note"])
        if len(out):
            out["known_time"] = as_datetime(out["known_time"], utc=True)
        return out

    def revisions(self, series: str, known_from, known_to) -> pd.DataFrame:
        """Values restated inside a knowledge window: rows whose valid_time had an earlier revision before ``known_from``."""
        self._gate_reads(known_from=known_from, known_to=known_to)
        rows = self._run(lambda: self._db.execute("SELECT id,entity,valid_time,known_time,value FROM obs WHERE series=? ORDER BY entity,valid_time,known_time,id", (str(series),)).fetchall())
        df = pd.DataFrame(rows, columns=["id", "entity", "valid_time", "known_time", "value"])
        if df.empty:
            return df
        df["revision"] = df.groupby(["entity", "valid_time"]).cumcount()
        lo, hi = _iso(known_from), _iso(known_to)
        return df[(df["revision"] > 0) & (df["known_time"] >= lo) & (df["known_time"] <= hi)].reset_index(drop=True)

    def snapshot(self, series: str, known_at) -> dict:
        """The content of a series as known at ``known_at`` with its hash: identical on every call, however many revisions arrive later."""
        df = self.as_of(series, None, known_at)
        h = frame_hash(df.assign(valid_time=df["valid_time"].astype("int64"), known_time=df["known_time"].astype("int64")) if len(df) else df)
        return {"series": series, "known_at": _iso(known_at), "rows": int(len(df)), "sha256": h["sha256"], "frame": df}

    def count(self) -> int:
        return int(self._run(lambda: self._db.execute("SELECT COUNT(*) FROM obs").fetchone()[0]))


class FeatureStore:
    """Versioned features with the instant each value became known, on a ``BitemporalStore``. A feature is read only as of the decision time, so a recomputed or late-corrected value never leaks backwards."""

    def __init__(self, store: BitemporalStore | None = None):
        self.store = store or BitemporalStore()

    @staticmethod
    def _key(name: str, version: str) -> str:
        return f"feature:{name}@{version}"

    def put(self, name: str, version: str, entity: str, valid_time, known_time, value: float | None) -> int:
        return self.store.append(self._key(name, version), entity, valid_time, known_time, value, source="feature_store")

    def matrix(self, names: dict[str, str], decision_time, entities=None) -> tuple[pd.DataFrame, dict]:
        """``names`` maps feature -> version. The latest value of each feature known at ``decision_time`` per entity (rows) and the age of each. The second return is the ``known_at`` of every value used."""
        values, known = {}, {}
        for name, ver in names.items():
            d = self.store.as_of(self._key(name, ver), None, decision_time)
            if not len(d):
                continue
            d = d.sort_values("valid_time").groupby("entity").tail(1).set_index("entity")
            if entities is not None:
                d = d.reindex(list(entities))
            values[name] = d["value"]
            known[name] = d["known_time"]
        mat = pd.DataFrame(values)
        late = [n for n, s in known.items() if (s.dropna() > _utc(decision_time)).any()]
        if late:
            raise DataLayerError(f"features known after the decision time: {late}")
        return mat, {n: {str(k): (None if pd.isna(v) else v.isoformat()) for k, v in s.items()} for n, s in known.items()}


# ------------------------------------------------------------------------------------------------------------------ immutable dataset versions
MANIFEST_SCHEMA_VERSION = 1
"""Manifest schema versions of :class:`DatasetVersions`. Version 0 = manifests written before the field existed (no ``schema_version`` key; they verify exactly as before, their seal is over the stored
fields and they are NEVER rewritten). Version 1 adds ``schema_version`` itself. The content hash, the version id and ``experiment_manifest``'s ``manifest_id`` do not depend on the schema version, so
the same frame commits to the same content identity under either version."""


def manifest_schema_version(manifest: dict) -> int:
    """The schema version of a stored manifest: an absent field is version 0 (the reader for pre-field manifests); an unknown, non-integer or future version is refused."""
    v = manifest.get("schema_version", 0)
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= MANIFEST_SCHEMA_VERSION:
        raise DataLayerError(f"unsupported dataset manifest schema_version {v!r} (this reader supports 0..{MANIFEST_SCHEMA_VERSION})")
    return v


try:
    import fcntl
except ImportError:                                                         # not POSIX: the thread lock alone
    fcntl = None
_COMMIT_LOCK = threading.RLock()


def _same_content(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Equality of two frames by VALUE and TYPE of every label and cell, independent of the content hash (so a hash collision cannot pass it): labels with their types, index levels with their zone-awareness, every cell
    exactly (integers as integers, instants and durations by exact seconds + nanoseconds, missing equals missing only)."""
    from ..ml.provenance import _enc_cell, _time_parts, _tz_key
    if a.shape != b.shape or a.index.nlevels != b.index.nlevels:
        return False
    if list(a.index.names) != list(b.index.names):                                              # index names, categorical categories / ordered flag and dtypes are part of the content
        return False
    for x, y in zip(a.dtypes.tolist(), b.dtypes.tolist()):
        if isinstance(x, pd.CategoricalDtype) or isinstance(y, pd.CategoricalDtype):
            if not (isinstance(x, pd.CategoricalDtype) and isinstance(y, pd.CategoricalDtype)) or x.ordered != y.ordered or [_enc_cell(c) for c in x.categories.tolist()] != [_enc_cell(c) for c in y.categories.tolist()]:
                return False
    if [_enc_cell(c) for c in a.columns] != [_enc_cell(c) for c in b.columns]:
        return False

    def col(x) -> list:
        x = pd.Series(x)
        if getattr(x.dtype, "kind", "O") in "Mm":
            m, sec, frac = _time_parts(x)
            z = getattr(x.dtype, "tz", None)
            tz = None if z is None else _tz_key(z)                                              # the zone NAME, not only awareness: Asia/Tokyo and UTC are different datasets
            return [(tz, bool(mm), int(ss), int(ff)) for mm, ss, ff in zip(m, sec, frac)]
        return [_enc_cell(v) for v in x.tolist()]
    for i in range(a.index.nlevels):
        if col(a.index.get_level_values(i)) != col(b.index.get_level_values(i)):
            return False
    return all(col(a.iloc[:, j]) == col(b.iloc[:, j]) for j in range(a.shape[1]))


class DatasetVersions:
    """Content-addressed, write-once dataset versions on disk: ``<root>/<name>/<version>/{data.parquet,manifest.json}``. Committing the same content under the same parent returns the same version; a version is never rewritten (files are made read-only and ``verify`` recomputes the hash)."""

    def __init__(self, root: str | Path, naive_clock: str = "refuse"):
        refuse_zoneless_known(None, "naive_clock", naive_clock)
        self.naive_clock = naive_clock
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _version_id(name: str, content: str, parent: str | None) -> str:
        return hashlib.sha256(canon({"name": name, "content": content, "parent": parent}).encode()).hexdigest()[:16]

    def commit(self, name: str, frame: pd.DataFrame, parent: str | None = None, meta: dict | None = None, known_at=None, source: str = "platform") -> dict:
        """Commit a version. Writers are serialised (a thread lock and an advisory file lock on the store root) so two concurrent commits of the same content never see a half-written directory."""
        from ..dataplatform import audit_guard
        audit_guard.install()                                                                  # round 9: the runtime guard for in-process writers (inert unless an activation record is in force)
        if known_at is not None:
            refuse_zoneless_known(known_at, "known_at", self.naive_clock)                      # the strict gate, before any lock or write
        with _COMMIT_LOCK:
            lock = open(self.root / ".commit.lock", "a")
            try:
                if fcntl is not None:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                return self._commit(name, frame, parent, meta, known_at, source)
            finally:
                lock.close()                                                # closing releases the advisory lock

    def _commit(self, name: str, frame: pd.DataFrame, parent: str | None, meta: dict | None, known_at, source: str) -> dict:
        if not isinstance(name, str) or not name or "/" in name or name.startswith(".") or len(name) > 120:
            raise DataLayerError("dataset name must be a plain identifier (a string of at most 120 characters)")
        if parent is not None and not self._dir(name, parent).exists():
            raise DataLayerError(f"parent version {parent!r} of {name!r} does not exist")
        if known_at is not None:
            refuse_zoneless_known(known_at, "known_at", self.naive_clock)
        stamp = None if known_at is None else _iso(known_at)
        if parent is not None and stamp is None and self.manifest(name, parent).get("known_at") is not None:
            raise DataLayerError("a version derived from a stamped parent needs its own known_at: a derived dataset must not lose its availability stamp")
        if parent is not None and stamp is not None:
            before = self.manifest(name, parent).get("known_at")
            if before is not None and _stamp(stamp, "known_at") < _stamp(before, "known_at"):
                raise DataLayerError(f"a version cannot be known ({stamp}) before the version it derives from ({before}): the derived dataset would be visible to a decision that cannot yet see its source")
        if not isinstance(frame, pd.DataFrame):
            raise DataLayerError("a dataset version is a DataFrame")
        if not frame.columns.is_unique:
            raise DataLayerError(f"{name}: duplicate column names {sorted({str(c) for c in frame.columns[frame.columns.duplicated()]})} cannot be stored (a column is addressed by its name)")
        if frame.shape[1] == 0:
            raise DataLayerError(f"{name}: a frame with no columns cannot be stored (the parquet round trip loses its rows)")
        h = frame_hash(frame)
        vid = self._version_id(name, h["sha256"], parent)
        d = self._dir(name, vid)
        if d.exists():
            have = self.manifest(name, vid)
            if int(have.get("content", {}).get("hash_version", 1)) < 4:
                raise DataLayerError(f"{name}@{vid} was committed with the legacy content hash (version {have.get('content', {}).get('hash_version', 1)}), which can give two different frames one id: it is not trusted to say this frame is the same; commit the frame under a new name or verify the stored one")
            if not _same_content(pd.read_parquet(d / "data.parquet"), frame):                  # the id is a hash: equal ids are accepted only when the stored frame really equals the new one
                raise DataLayerError(f"{name}@{vid}: the stored frame differs from the frame being committed although the content hashes are equal (identity collision); refused, nothing returned")
            if stamp is not None or have.get("known_at") is not None:                  # the version id does not cover known_at: a second commit that states a DIFFERENT availability is a conflict, never silently dropped
                same = stamp is None or (have.get("known_at") is not None and _stamp(stamp, "known_at") == _stamp(have["known_at"], "known_at"))
                if not same:
                    raise DataLayerError(f"{name}@{vid} was already committed with known_at={have.get('known_at')}; this commit states known_at={stamp}: a conflicting availability stamp is refused (commit new content, or pass the original stamp)")
            return have
        import shutil
        import uuid
        d.parent.mkdir(parents=True, exist_ok=True)
        self.sweep_stale_tmp(name)
        tmp = d.parent / f".tmp-{vid}-{uuid.uuid4().hex[:8]}"                                  # written beside the final directory and renamed in one step: a failure leaves no version behind
        try:
            tmp.mkdir()
            (tmp / "owner.pid").write_text(str(os.getpid()))                                    # lets a later sweep tell a killed writer from a live one
            data = tmp / "data.parquet"
            try:
                frame.to_parquet(data)
                back = pd.read_parquet(data)
                same = frame_hash(back)["sha256"] == h["sha256"] and _same_content(back, frame)
            except Exception as exc:                                                            # noqa: BLE001  (the writer / reader raise many types; one typed refusal for all)
                raise DataLayerError(f"{name}: the frame cannot be stored as parquet ({type(exc).__name__}: {str(exc)[:200]}); nothing was written") from exc
            if not same:
                raise DataLayerError(f"{name}: the frame does not survive the parquet round trip unchanged (a tuple, Decimal or other cell type, or a layout parquet cannot hold): it would not verify or load back, so it is refused and nothing was written")
            manifest = {"schema_version": MANIFEST_SCHEMA_VERSION, "name": name, "version": vid, "parent": parent, "content": h, "meta": meta or {}, "known_at": stamp, "source": source,
                        "created_at": _iso(pd.Timestamp.now(tz="UTC")), "file_sha256": hashlib.sha256(data.read_bytes()).hexdigest()}
            manifest["manifest_sha256"] = self._seal(manifest)
            mp = tmp / "manifest.json"
            mp.write_text(json.dumps(manifest, sort_keys=True, indent=1, default=str))
            (tmp / "owner.pid").unlink()
            os.replace(tmp, d)                                                                  # atomic on one file system
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        for p in (d / "data.parquet", d / "manifest.json"):
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        return manifest

    @staticmethod
    def _seal(manifest: dict) -> str:
        """The hash of every manifest field but the seal itself: the availability stamp, the source, the metadata and the parent are covered, not only the content."""
        body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()

    def _dir(self, name: str, version: str) -> Path:
        if not isinstance(name, str) or len(name) > 120 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or ".." in name or not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{16}", version):
            raise DataLayerError("dataset name must be a plain identifier and a version a 16-hex id (a path such as '../x' is refused)")
        return self.root / name / version

    def manifest(self, name: str, version: str) -> dict:
        p = self._dir(name, version) / "manifest.json"
        if not p.exists():
            raise DataLayerError(f"no version {version!r} of {name!r}")
        return json.loads(p.read_text())

    def load(self, name: str, version: str, verify: bool = True) -> pd.DataFrame:
        if verify:
            v = self.verify(name, version)
            if not v["ok"]:
                raise DataLayerError(f"version {version} of {name} failed its integrity check: {v['problems']}")
        return pd.read_parquet(self._dir(name, version) / "data.parquet")

    def verify(self, name: str, version: str, _seen: tuple = ()) -> dict:
        """Integrity of this version AND of every ancestor (a child whose parent was altered does not verify). A manifest written before the seal existed verifies as before and is reported as
        ``unsealed`` (its availability stamp is then not covered)."""
        m = self.manifest(name, version)
        data = self._dir(name, version) / "data.parquet"
        problems = []
        try:
            manifest_schema_version(m)
        except DataLayerError as exc:
            problems.append(str(exc))
        if not data.exists():
            problems.append("data file missing")
        else:
            if hashlib.sha256(data.read_bytes()).hexdigest() != m["file_sha256"]:
                problems.append("file bytes differ from the manifest")
            try:
                if frame_hash(pd.read_parquet(data), int(m["content"].get("hash_version", 1)))["sha256"] != m["content"]["sha256"]:
                    problems.append("content hash differs from the manifest")
            except Exception as exc:                                  # noqa: BLE001  (a destroyed footer: pyarrow raises ArrowInvalid, an OSError family or a ValueError)
                problems.append(f"data file cannot be read as parquet ({type(exc).__name__})")
        if m["version"] != self._version_id(name, m["content"]["sha256"], m["parent"]):
            problems.append("version id does not match its content and parent")
        out_extra = {}
        if "manifest_sha256" in m:
            if m["manifest_sha256"] != self._seal(m):
                problems.append("manifest fields (known_at, source, meta, parent or hashes) differ from their seal")
        else:
            out_extra["unsealed"] = True
        parent = m.get("parent")
        if parent is not None and version not in _seen:
            try:
                before = self.manifest(name, parent).get("known_at")                  # the ordering that commit() enforces holds for a stored pair as well (a child resealed with an earlier stamp)
                if before is not None and m.get("known_at") is not None and _stamp(m["known_at"], "known_at") < _stamp(before, "known_at"):
                    problems.append(f"known_at ({m['known_at']}) is before its parent's ({before}): a version cannot be known before the version it derives from")
            except (DataLayerError, ValueError):
                pass                                                                 # a missing or unreadable parent is reported just below
            try:
                up = self.verify(name, parent, _seen + (version,))
                problems.extend(f"ancestor {parent}: {p}" for p in up["problems"])
            except DataLayerError:
                problems.append(f"ancestor {parent} is missing")
        return {"ok": not problems, "problems": problems, **out_extra}

    def lineage(self, name: str, version: str) -> list[dict]:
        """From the version back to its first ancestor."""
        out, v, seen = [], version, set()
        while v is not None:
            if v in seen:
                raise DataLayerError("cycle in the version lineage")
            seen.add(v)
            m = self.manifest(name, v)
            out.append({k: m[k] for k in ("version", "parent", "known_at", "created_at", "source")} | {"sha256": m["content"]["sha256"], "rows": m["content"]["rows"]})
            v = m["parent"]
        return out

    TMP_MAX_AGE_S = 3600.0

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def sweep_stale_tmp(self, name: str | None = None, max_age_s: float | None = None) -> list[str]:
        """Remove the hidden ``.tmp-*`` directories a killed commit left behind: older than ``max_age_s`` AND (no owner marker, or the owner process is gone). A live writer's directory is never touched. Returns the names removed."""
        import shutil
        import time as _time
        age = self.TMP_MAX_AGE_S if max_age_s is None else float(max_age_s)
        bases = [self.root / name] if name else [p for p in self.root.iterdir() if p.is_dir()]
        gone: list[str] = []
        for base in bases:
            if not base.is_dir():
                continue
            for p in base.iterdir():
                if not (p.is_dir() and p.name.startswith(".tmp-")):
                    continue
                try:
                    old = _time.time() - p.stat().st_mtime > age
                    marker = p / "owner.pid"
                    alive = marker.exists() and self._pid_alive(int(marker.read_text().strip() or 0))
                except (OSError, ValueError):
                    old, alive = True, False
                if old and not alive:
                    shutil.rmtree(p, ignore_errors=True)
                    gone.append(p.name)
        return gone

    def versions(self, name: str) -> list[str]:
        base = self.root / name
        if base.exists():
            self.sweep_stale_tmp(name)
        return sorted(p.name for p in base.iterdir() if re.fullmatch(r"[0-9a-f]{16}", p.name) and (p / "manifest.json").exists()) if base.exists() else []


def experiment_manifest(datasets: dict[str, tuple[str, str]], versions: DatasetVersions, code_hash: str | None = None, seed: int | None = None, params: dict | None = None) -> dict:
    """A reproducible manifest: the (name -> (name, version)) datasets an experiment used with their verified content hashes, plus code hash, seed and parameters; ``manifest_id`` hashes all of it, so equal manifests mean equal inputs."""
    items = {}
    for key, (name, version) in datasets.items():
        v = versions.verify(name, version)
        if not v["ok"]:
            raise DataLayerError(f"dataset {key}: {v['problems']}")
        m = versions.manifest(name, version)
        items[key] = {"name": name, "version": version, "sha256": m["content"]["sha256"], "known_at": m["known_at"]}
    body = {"datasets": items, "code_hash": code_hash, "seed": seed, "params": params or {}}
    return body | {"manifest_id": hashlib.sha256(canon(body).encode()).hexdigest()[:20]}


def snapshot_contract(name: str, version: str, versions: DatasetVersions, as_of, universe, fields, quality: dict | None = None):
    """The ``research.contracts.DataSnapshot`` view of a committed dataset version (validated on construction: a snapshot dated before the data became available is refused)."""
    from .contracts import DataSnapshot, Provenance

    m = versions.manifest(name, version)
    prov = Provenance(source=m["source"] if m["source"] in ("platform", "user_file", "downloaded", "simulated", "mixed", "unavailable") else "platform", dataset_key=f"{name}@{version}", content_hash=m["content"]["sha256"],
                      available_through=m["known_at"], lineage=tuple(x["version"] for x in versions.lineage(name, version)))
    return DataSnapshot(snapshot_id=f"{name}@{version}", as_of=as_of, universe=tuple(universe), fields=tuple(fields), provenance=prov, quality=quality or {})


# ------------------------------------------------------------------------------------------------------------------ corporate actions and delisting
ACTION_COLUMNS = ("ex_date", "kind", "value")



def _datetimes(col: pd.Series, name: str, allow_missing: bool = False) -> pd.Series:
    """A datetime column from user values: already-datetime dtypes pass, anything else is read element by element with :func:`_stamp` (numbers are refused, not read as epoch nanoseconds)."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return col
    return _tp.time_series(col, name, DataLayerError, allow_missing=allow_missing)


def _actions(actions: pd.DataFrame | None) -> pd.DataFrame:
    if actions is None or not len(actions):
        return pd.DataFrame({"ex_date": pd.to_datetime([]), "kind": [], "value": []})
    miss = set(ACTION_COLUMNS) - set(actions.columns)
    if miss:
        raise DataLayerError(f"actions lack {sorted(miss)}")
    a = actions.copy()
    a["ex_date"] = _datetimes(a["ex_date"], "ex_date")
    if "recorded_at" in a.columns:
        a["recorded_at"] = _datetimes(a["recorded_at"], "recorded_at", allow_missing=True)
    bad = ~a["kind"].isin(("split", "dividend"))
    if bad.any():
        raise DataLayerError(f"unknown action kinds {sorted(a.loc[bad, 'kind'].unique())}: use 'split' (value = new shares per old) or 'dividend' (cash per post-split share)")
    values = []
    for kind, x in zip(a["kind"], a["value"]):
        if kind == "split":
            v = finite_number(x, "a split ratio", low=0.0, high=MAX_SPLIT_RATIO, low_open=True, error=DataLayerError)
        else:
            v = finite_number(x, "a dividend per share", low=0.0, high=MAX_DIVIDEND_PER_SHARE, error=DataLayerError)
        values.append(v)
    a["value"] = values
    return a.sort_values("ex_date").reset_index(drop=True)


def adjust_prices(close: pd.Series, actions: pd.DataFrame | None, known_at=None, naive_clock: str = "refuse") -> pd.DataFrame:
    """Backward-adjusted prices from an UNADJUSTED close (see the module docstring for the convention). Returns ``close``, ``factor``, ``adjusted`` and ``total_return``.

    ``known_at``: the series and the actions are truncated to that date (and to ``recorded_at <= known_at`` when the actions carry it): the adjustment a researcher had on that day."""
    if naive_clock not in NAIVE_CLOCK_POLICIES:
        raise DataLayerError(f"naive_clock must be one of {NAIVE_CLOCK_POLICIES}, got {naive_clock!r}")
    if naive_clock == "refuse":                                                                      # the strict READ and vector gates: known_at and the recorded_at column decide what is visible
        refuse_zoneless_known(known_at, "known_at", "refuse") if known_at is not None else None
        if actions is not None and "recorded_at" in getattr(actions, "columns", ()):
            _tp.refuse_naive_clock_times(actions["recorded_at"], "recorded_at", DataLayerError)
    c = close.astype(float).copy()
    c.index = _tp.time_index(c.index, "close index", DataLayerError)          # a numeric (yyyymmdd) index would be read as 1970 instants and every ex-date would fall after the data
    c = c.sort_index()
    if (c <= 0).any() or c.isna().any():
        raise DataLayerError("close must be positive and complete (clean it first); a missing price cannot be adjusted")
    act = _actions(actions)
    if known_at is not None:
        t = _stamp(known_at, "known_at")
        c = c[c.index <= t]
        act = act[act["ex_date"] <= t]
        if "recorded_at" in act.columns:
            act = act[act["recorded_at"].fillna(pd.Timestamp.min) <= t]
    idx = c.index
    factor = pd.Series(1.0, index=idx)
    for r in act.itertuples(index=False):
        pos = idx.searchsorted(r.ex_date)
        if pos == 0 or pos >= len(idx):
            if pos >= len(idx):
                continue                                                                               # ex-date after the data: no price is affected
            raise DataLayerError(f"action on {r.ex_date.date()} is on or before the first price: no prior price to adjust")
        f = 1.0
        if r.kind == "split":
            f = 1.0 / float(r.value)
        else:
            pex = float(c.iloc[pos])
            f = pex / (pex + float(r.value))
        factor.iloc[:pos] *= f
    adj = c * factor
    return pd.DataFrame({"close": c, "factor": factor, "adjusted": adj, "total_return": adj.pct_change()})


def apply_delisting(returns: pd.Series, delist_date, policy: str, delist_return: float | None = None) -> dict:
    """End a return series at its delisting date with an explicit terminal return, and say what was assumed.

    ``policy``: ``supplied`` (``delist_return`` is required: the recorded return from the data vendor), ``zero_optimistic`` (0%: the survivorship-biased default, labelled), ``performance_loss`` (-30%, the
    convention of Shumway (1997, J. Finance 52(1):327-340) for a missing return at a performance-related delisting (CRSP codes 400-591), as described in later literature; the paper's own table was not
    re-read here. An ASSUMPTION for use only when the delisting reason is a failure and the return is missing). There is no silent default:
    leaving a delisted name out, or ending it at its last price, flatters every backtest that held it."""
    r = returns.astype(float).sort_index()
    d = _stamp(delist_date, "delist_date")
    if policy == "supplied":
        if delist_return is None or not np.isfinite(delist_return) or delist_return <= -1.0:
            raise DataLayerError("policy 'supplied' needs a finite delist_return > -1")
        dr, note = float(delist_return), "terminal return supplied by the data source"
    elif policy == "zero_optimistic":
        dr, note = 0.0, "OPTIMISTIC: terminal return 0 (ended at the last price); survivorship-biased when the delisting was a failure"
    elif policy == "performance_loss":
        dr, note = -0.30, "ASSUMPTION: -30% terminal return, the Shumway (1997) convention for a missing performance-delisting return (paper table not re-read); a placeholder, not an estimate for this name"
    else:
        raise DataLayerError("policy must be 'supplied', 'zero_optimistic' or 'performance_loss'")
    kept = r[r.index <= d]
    if not len(kept):
        raise DataLayerError("no returns on or before the delisting date")
    if kept.index[-1] == d:
        kept.iloc[-1] = (1.0 + kept.iloc[-1]) * (1.0 + dr) - 1.0
    else:
        kept = pd.concat([kept, pd.Series([dr], index=[d])])
    return {"returns": kept, "terminal_return": dr, "policy": policy, "assumption": note, "delist_date": str(d.date())}


# ------------------------------------------------------------------------------------------------------------------ alignment and quality
def align_asof(series: dict[str, pd.DataFrame], decision_times, max_age: pd.Timedelta | None = None, naive_clock: str = "refuse") -> pd.DataFrame:
    """Multi-market alignment on availability. Each frame has ``available_at`` and ``value``; for every decision time the latest value with ``available_at <= decision_time`` (never the value of the same calendar day if it was published later), with its age.
    Values older than ``max_age`` become NaN rather than silently stale. Returns columns ``<name>`` and ``<name>_age_hours``."""
    max_age = None if max_age is None else _tp.parse_duration(max_age, "max_age", DataLayerError)          # NaT / '' would switch the stale check off
    if naive_clock not in NAIVE_CLOCK_POLICIES:
        raise DataLayerError(f"naive_clock must be one of {NAIVE_CLOCK_POLICIES}, got {naive_clock!r}")
    if naive_clock == "refuse":                                          # the vector strict gate: the alignment IS the look-ahead decision (legacy: naive_clock='utc')
        _tp.refuse_naive_clock_times(decision_times, "decision_times", DataLayerError)
    t = _tp.time_list(decision_times, "decision_times", DataLayerError, utc=True).sort_values()
    out_unit = t.unit                                                                                  # the answer keeps the unit the decision times arrived in
    try:
        t = t.as_unit("ns")                                                         # ONE merge unit: the answer must not depend on how a column or the text was parsed (ns / us / ms / s)
    except (OverflowError, ValueError) as error:
        raise DataLayerError(f"decision_times are outside the supported range: {error}") from None
    left = pd.DataFrame({"decision": t})
    for name, f in series.items():
        if not {"available_at", "value"} <= set(f.columns):
            raise DataLayerError(f"{name}: needs 'available_at' and 'value'")
        g = f[["available_at", "value"]].copy()
        if naive_clock == "refuse":
            _tp.refuse_naive_clock_times(g["available_at"], f"{name}.available_at", DataLayerError)
        try:
            g["available_at"] = pd.Series(_tp.time_list(g["available_at"], f"{name}.available_at", DataLayerError, utc=True).as_unit("ns"), index=g.index)
        except (OverflowError, ValueError) as error:
            if isinstance(error, DataLayerError):
                raise
            raise DataLayerError(f"{name}.available_at is outside the supported range: {error}") from None
        g = g.sort_values("available_at").rename(columns={"available_at": f"{name}__at", "value": name})
        left = pd.merge_asof(left, g, left_on="decision", right_on=f"{name}__at", direction="backward")
        age = (left["decision"] - left[f"{name}__at"]).dt.total_seconds() / 3600.0
        if max_age is not None:
            stale = age > max_age.total_seconds() / 3600.0
            left.loc[stale, name] = np.nan
            age = age.where(~stale)
        left[f"{name}_age_hours"] = age
        left = left.drop(columns=[f"{name}__at"])
    left["decision"] = left["decision"].dt.as_unit(out_unit)
    return left.set_index("decision")


@dataclass
class QualityScore:
    score: float
    components: dict
    findings: list

    def as_dict(self) -> dict:
        return {"score": self.score, "components": self.components, "findings": self.findings, "definition": QUALITY_DEFINITION, "label": "uncalibrated heuristic"}


QUALITY_DEFINITION = ("score = 100 * completeness * (1 - 0.25 * n_error_checks - 0.05 * n_warning_checks) floored at 0, where completeness is the share of expected business days present and the counts are of DISTINCT failing "
                      "checks from data.health.check_series. A transparent heuristic for ranking inputs and gating research; it has not been calibrated against forecast error.")


def quality_score(frame: pd.DataFrame, name: str, asset_class: str = "equity", as_of=None, max_age_days: float | None = None, naive_clock: str = "refuse") -> QualityScore:
    if as_of is not None:
        refuse_zoneless_known(as_of, "as_of", naive_clock)
    from ..data.health import check_series

    as_of = None if as_of is None else _stamp(as_of, "as_of")
    if frame is not None and len(frame):
        _span = _tp.time_index(frame.index, "frame index", DataLayerError)
        span_years = (_span.max() - _span.min()).days / 365.25
        if span_years > MAX_QUALITY_SPAN_YEARS:
            raise DataLayerError(f"the series spans {span_years:.0f} years; the checks and the completeness calendar are built day by day (about {QUALITY_SECONDS_PER_YEAR * 1e3:.1f} ms per year of span, measured), so a span above {MAX_QUALITY_SPAN_YEARS} years is refused: "
                                 "check the dates (a 0001-01-01 placeholder is the usual cause)")

    findings = check_series(frame, name, asset_class=asset_class, as_of=as_of, max_age_days=max_age_days)
    errs = {f.check for f in findings if f.severity == "error"}
    warns = {f.check for f in findings if f.severity == "warning"}
    if frame is None or not len(frame):
        completeness = 0.0
    else:
        idx = _span.normalize().unique()
        exp = pd.date_range(idx.min(), idx.max(), freq="D" if asset_class.startswith("crypto") else "B")
        completeness = float(min(1.0, len(idx.intersection(exp)) / max(1, len(exp))))
    penalty = max(0.0, 1.0 - 0.25 * len(errs) - 0.05 * len(warns))
    return QualityScore(round(100.0 * completeness * penalty, 2), {"completeness": completeness, "error_checks": sorted(errs), "warning_checks": sorted(warns), "penalty_factor": penalty}, [f.as_dict() for f in findings])
