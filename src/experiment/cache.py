"""Content-addressed artifact cache whose key is the EXECUTION identity (P25.03.01 / P25.03.02 support; owner directive: cache reuse must not bypass a stricter operator floor).

The key is :func:`identity_v2.execution_identity` over every part (semantic spec, dataset hashes, code revision, dependency versions, seed, research tier, policy version, effective policy, node, input hashes).
Because the effective policy and the policy version are parts of the key, a result computed under a permissive environment is a MISS under a stricter one. As defence in depth, every hit is (1) verified against
its recorded artifact hash and (2) re-judged against the CURRENT environment: an entry whose tier the current environment forbids is refused even if its key was forged or reached by other means.

In-memory by default; ``root`` persists entries as JSON files named by key (atomic replace). It stores a JSON-able payload and its label; it never stores secrets and never writes outside ``root``.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from ..dataplatform import temporal_v2 as tv
from . import identity_v2 as iv
from . import inheritance as inh
from .verdict import EnvironmentRestrictions


DEFAULT_MAX_ENTRIES = 1024
FILE_SCHEMA = 1                      # version of a persisted entry file (a file without the field is version 0, read as before); a newer version is refused
HOLDOUT_LEDGER_SCHEMA = "consumed-holdouts-v1"


class CacheRefusal(ValueError):
    """A hit that must not be served (corrupt entry, or the current environment forbids its tier)."""


_TAG = "__t__"


def _text_ok(t: str) -> str:
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in t):
        raise CacheRefusal("a text with a lone surrogate cannot be cached exactly (its escaped form would read back as another text): refused")
    return t


def encode_payload(obj, canonical: bool = False):
    """Plain JSON data is unchanged; everything JSON would silently change is TAGGED so a persisted hit is EXACTLY the stored object: a tuple, a dict with a non-text key (or a ``__t__`` key), bytes, a numpy scalar or
    array. Anything else (an object, a frame, a set) is refused: a payload that cannot round-trip is never cached."""
    import numpy as np
    if type(obj) is str:
        return _text_ok(obj)
    if obj is None or type(obj) is bool or type(obj) in (int, float):
        return obj
    if isinstance(obj, str) or isinstance(obj, bool):
        raise CacheRefusal(f"a {type(obj).__name__} payload cannot be cached exactly")
    if isinstance(obj, list) and type(obj) is list:
        return [encode_payload(x, canonical) for x in obj]
    if type(obj) is tuple:
        return {_TAG: "tuple", "v": [encode_payload(x, canonical) for x in obj]}
    if type(obj) is dict:
        if all(type(k) is str and k != _TAG for k in obj):
            return {_text_ok(k): encode_payload(v, canonical) for k, v in obj.items()}
        items = [[encode_payload(k, canonical), encode_payload(v, canonical)] for k, v in obj.items()]
        return {_TAG: "dict", "items": sorted(items, key=lambda kv: json.dumps(kv[0], sort_keys=True, separators=(",", ":"))) if canonical else items}
    if type(obj) is bytes:
        return {_TAG: "bytes", "v": obj.hex()}
    if isinstance(obj, (np.generic, np.ndarray)) and (obj.dtype.kind not in "biuf" or obj.dtype.itemsize > 8):
        raise CacheRefusal(f"a numpy {obj.dtype} value cannot be cached exactly (only bool, integer and float types up to 64 bits): refused")
    if isinstance(obj, np.generic):
        return {_TAG: "np", "dtype": obj.dtype.str, "v": encode_payload(obj.item())}
    if type(obj) is np.ndarray:
        return {_TAG: "ndarray", "dtype": obj.dtype.str, "shape": list(obj.shape), "v": [encode_payload(x, canonical) for x in obj.ravel().tolist()]}
    raise CacheRefusal(f"a {type(obj).__name__} payload cannot be cached exactly: use plain JSON data, tuples, dicts with hashable plain keys, bytes or numpy scalars and arrays")


def decode_payload(obj):
    """Inverse of :func:`encode_payload`."""
    import numpy as np
    if isinstance(obj, list):
        return [decode_payload(x) for x in obj]
    if isinstance(obj, dict):
        kind = obj.get(_TAG) if _TAG in obj else None
        if kind == "tuple" and set(obj) == {_TAG, "v"}:
            return tuple(decode_payload(x) for x in obj["v"])
        if kind == "dict" and set(obj) == {_TAG, "items"}:
            return {decode_payload(k): decode_payload(v) for k, v in obj["items"]}
        if kind == "bytes" and set(obj) == {_TAG, "v"}:
            return bytes.fromhex(obj["v"])
        if kind == "np" and set(obj) == {_TAG, "dtype", "v"}:
            return np.dtype(obj["dtype"]).type(decode_payload(obj["v"]))
        if kind == "ndarray" and set(obj) == {_TAG, "dtype", "shape", "v"}:
            return np.array(decode_payload(obj["v"]), dtype=np.dtype(obj["dtype"])).reshape(obj["shape"])
        return {k: decode_payload(v) for k, v in obj.items()}
    return obj


def _exact(a, b) -> bool:
    """Equal values of identical types, recursively (dict order is not part of a dict's value)."""
    import numpy as np
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(_exact(a[k], b[k]) for k in a) and all(type(k1) is type(k2) for k1, k2 in zip(sorted(a, key=repr), sorted(b, key=repr)))
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(_exact(x, y) for x, y in zip(a, b))
    if type(a) is np.ndarray:
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    return a == b


def _payload_hash(payload) -> str:
    """Hash of the TAGGED encoding: identical to the old spelling for plain JSON data, and different for {1: 'a'} and {'1': 'a'} (they used to collide)."""
    try:
        text = json.dumps(encode_payload(payload, True), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, CacheRefusal):
            raise
        raise CacheRefusal(f"the payload is not cacheable: {exc}") from None
    return "artifact-v1:" + hashlib.sha256(("cache-payload/v1\n" + text).encode("ascii")).hexdigest()


def holdout_ledger_digest(ledger) -> str:
    """Digest of a consumed-holdout ledger state, given as the mapping ``src.research.prereg.load_consumed`` returns (READ-ONLY: this module never opens, writes or changes a ledger or any holdout data).
    A malformed ledger is :class:`CacheRefusal` (fail closed: no cached result is served on a ledger that cannot be read)."""
    if not isinstance(ledger, Mapping) or ledger.get("schema") != HOLDOUT_LEDGER_SCHEMA or not isinstance(ledger.get("holdouts"), list) or not ledger["holdouts"]:
        raise CacheRefusal("the holdout ledger is malformed: no cached result is served")
    try:
        body = json.dumps(ledger, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError):
        raise CacheRefusal("the holdout ledger is not plain data: no cached result is served") from None
    return "ledger-v1:" + hashlib.sha256(("holdout-ledger/v1\n" + body).encode("ascii")).hexdigest()


_LEDGER_ZONE = tv.TimezonePolicy("holdout-ledger-dates", "UTC")      # the ledger's dates are UTC calendar dates; a date-only covers_through is inclusive of that whole day (conservative)


def _check_window(window) -> None:
    """A window is a ``(start, end)`` pair of instants: never a flag, NaN, infinity or a bare number, and not a text or a longer sequence."""
    if not isinstance(window, (tuple, list)) or len(window) != 2:
        raise CacheRefusal("window is a (start, end) pair of instants")
    for w in window:
        if isinstance(w, (bool, int, float)) or w is None:
            raise CacheRefusal(f"a window bound is an instant (text or timestamp), got {w!r}")


def _consumed_overlap(ledger: Mapping, assets, window) -> list:
    """Ids of consumed holdouts that cover any of ``assets`` inside ``window = (start, end)`` (aware instants)."""
    from ..dataplatform.temporal_v2 import to_utc_ns
    if isinstance(assets, str) or not hasattr(assets, "__iter__"):
        raise CacheRefusal("assets (a list of tickers) and window (start, end) are both required for a holdout check")
    _check_window(window)
    assets = {str(a).strip().upper() for a in assets}
    s, e = to_utc_ns(window[0], "window start", error=CacheRefusal), to_utc_ns(window[1], "window end", error=CacheRefusal)
    hits = []
    for h in ledger["holdouts"]:
        try:
            lo = to_utc_ns(h["covers_from"], "covers_from", policy=_LEDGER_ZONE, error=CacheRefusal)
            hi = to_utc_ns(h["covers_through"], "covers_through", policy=_LEDGER_ZONE, error=CacheRefusal) + (pd.Timedelta(days=1) if len(str(h["covers_through"]).strip()) == 10 else pd.Timedelta(0))
            if assets & {str(a).strip().upper() for a in h["assets"]} and s <= hi and e >= lo:
                hits.append(h["holdout_id"])
        except (KeyError, TypeError):
            raise CacheRefusal("a holdout ledger entry is malformed: no cached result is served") from None
    return sorted(hits)


class ArtifactCache:
    """Execution-identity keyed cache. BOUNDED: at most ``max_entries`` entries PER DIRECTORY (default 1024) when persisted: every write, eviction and recency update takes an exclusive file lock on
    ``<root>/.cache.lock`` and counts the files on disk, so several instances and processes sharing a root cannot exceed the bound. DOCUMENTED EVICTION (deterministic, no wall clock): the least recently used
    UNPINNED entry goes first (recency = a logical counter, global per directory, bumped by every put and served get and stored in the entry's ``seq``); a pinned entry (``pin(key)`` / ``pin_manifest``,
    recorded in the entry file so every instance sees it) is never evicted, and if every entry is pinned the ``put`` is refused rather than evicting one. In-memory caches (no root) follow the same rules.

    Holdout ledger (P25.03.02), FAIL CLOSED: an entry stored under a ledger digest is served only to a caller that supplies the same ledger; its stored assets / window (or the caller's) must clear the
    consumed holdouts; an entry that stored a digest but no scope and a caller that gives none is refused (what it covers is unknown)."""

    def __init__(self, root=None, *, max_entries: int = DEFAULT_MAX_ENTRIES):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise CacheRefusal("max_entries is a whole number of at least 1")
        self._mem: dict = {}
        self.max_entries = max_entries
        self.root = None if root is None else Path(root)
        self.events: list = []
        self._order: dict = {}                     # in-memory mode only: key -> recency counter
        self._pinned: set = set()
        self._tick = 0
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            self._scan()                                     # a corrupt entry file is noticed (and logged) when the directory is read

    # ------------------------------------------------------------------------------------------------------------------ locking and disk view
    @contextlib.contextmanager
    def _lock(self):
        if self.root is None:
            yield
            return
        with open(self.root / ".cache.lock", "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _scan(self) -> dict:
        """``{key: (seq, pinned)}`` of the entries on disk (under the lock)."""
        out = {}
        for f in sorted(self.root.glob("exec-v*_*.json")):
            try:
                e = json.loads(f.read_text(encoding="utf-8"))
                out[e["key"]] = (int(e.get("seq", 0)), bool(e.get("pinned", False)))
            except (ValueError, KeyError, TypeError, OSError):
                self.events.append(("corrupt", f.name))
        return out

    def _view(self) -> dict:
        if self.root is None:
            return {k: (t, k in self._pinned) for k, t in self._order.items()}
        return self._scan()

    @staticmethod
    def key(**parts) -> str:
        return iv.execution_identity(**parts)

    @staticmethod
    def _check_key(key) -> str:
        if iv.parse_identity(key)[0] not in ("exec-v2", "exec-v3"):
            raise iv.IdentityError("a cache key is an exec-v2 or exec-v3 execution identity: a legacy dag-v1 or another scheme is never a key")
        return key

    def _path(self, key: str) -> Path:
        self._check_key(key)
        return self.root / (key.replace(":", "_") + ".json")

    def _write(self, key: str, entry: dict) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(entry, f)                                   # insertion order is kept: a persisted dict reads back in the order it was stored
            os.replace(tmp, self._path(key))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)                # a failed write leaves no temporary file behind
            raise

    def _next_tick(self, view: dict) -> int:
        self._tick = max([self._tick, *[t for t, _ in view.values()]]) + 1
        return self._tick

    # ------------------------------------------------------------------------------------------------------------------ pins, size
    def pin(self, key: str) -> None:
        """Protect an entry referenced by a run manifest from eviction (recorded in the entry file when persisted, so other instances honour it)."""
        self._check_key(key)
        self._pinned.add(key)
        if self.root is not None:
            with self._lock():
                p = self._path(key)
                if p.exists():
                    e = json.loads(p.read_text(encoding="utf-8"))
                    e["pinned"] = True
                    self._write(key, e)

    def pin_manifest(self, manifest) -> str:
        """Pin the execution identity a run manifest records (``manifest['identities']['execution_identity']``): an artifact a manifest references is never evicted."""
        key = manifest["identities"]["execution_identity"]
        self.pin(key)
        return key

    def unpin(self, key: str) -> None:
        self._check_key(key)
        self._pinned.discard(key)
        if self.root is not None:
            with self._lock():
                p = self._path(key)
                if p.exists():
                    e = json.loads(p.read_text(encoding="utf-8"))
                    if e.pop("pinned", None):
                        self._write(key, e)

    def __len__(self) -> int:
        return len(self._view())

    def _drop(self, key: str) -> None:
        self._mem.pop(key, None)
        self._order.pop(key, None)
        if self.root is not None:
            self._path(key).unlink(missing_ok=True)

    def _evict_locked(self, count: int) -> list:
        out = []
        for _ in range(count):
            cand = sorted((t, k) for k, (t, pinned) in self._view().items() if not pinned and k not in self._pinned)
            if not cand:
                break
            self._drop(cand[0][1])
            self.events.append(("evicted", cand[0][1]))
            out.append(cand[0][1])
        return out

    def evict(self, count: int = 1) -> list:
        """Evict ``count`` least recently used unpinned entries; returns the evicted keys. Never evicts a pinned entry."""
        with self._lock():
            return self._evict_locked(count)

    def put(self, key: str, payload, artifact: inh.TaggedArtifact, *, holdout_ledger=None, assets=None, window=None) -> str:
        self._check_key(key)
        h = _payload_hash(payload)
        if artifact.payload_hash != h:
            raise CacheRefusal("the labelled artifact does not describe this payload")
        artifact.verify()
        if not _exact(decode_payload(encode_payload(payload)), payload):
            raise CacheRefusal("the payload does not round-trip exactly through the cache encoding: refused")
        if artifact.label.tier == inh.FORMAL and holdout_ledger is None:
            raise CacheRefusal("a formal-tier result is cached only together with the consumed-holdout ledger it was computed under (the ledger check is mandatory for the formal tier)")
        scope = None
        if window is not None:
            _check_window(window)
        if holdout_ledger is not None and (assets is not None or window is not None):
            _consumed_overlap(holdout_ledger, assets, window)                      # validates the scope (raises CacheRefusal for a malformed one)
            scope = {"assets": sorted({str(a).strip().upper() for a in assets}), "window": [tv.to_utc_ns(w, "window", error=CacheRefusal).isoformat() for w in window]}
        with self._lock():
            view = self._view()
            if key not in view and len(view) >= self.max_entries:
                self._evict_locked(len(view) - self.max_entries + 1)
                if len(self._view()) >= self.max_entries:
                    raise CacheRefusal("the cache is full and every entry is pinned by a manifest: nothing was evicted and nothing was stored")
            tick = self._next_tick(self._view())
            entry = {"key": key, "file_schema": FILE_SCHEMA, "payload": payload if self.root is None else encode_payload(payload), "payload_hash": h, "artifact": json.loads(artifact.to_json()), "seq": tick, "pinned": key in self._pinned,
                     "holdout_ledger": None if holdout_ledger is None else holdout_ledger_digest(holdout_ledger), "holdout_scope": scope}
            if self.root is not None:
                self._write(key, entry)
            else:
                self._mem[key] = entry
                self._order[key] = tick
        return key

    def _load(self, key: str):
        if self.root is None:
            return self._mem.get(key)
        p = self._path(key)                                  # persisted: the disk is the single source of truth (another instance may have evicted or rewritten the entry)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                self.events.append(("corrupt", key))
        return None

    def _touch(self, key: str) -> None:
        with self._lock():
            if self.root is None:
                if key in self._order:
                    self._order[key] = self._next_tick(self._view())
                return
            p = self._path(key)
            if p.exists():
                try:
                    e = json.loads(p.read_text(encoding="utf-8"))
                except ValueError:
                    return
                e["seq"] = self._next_tick(self._scan())
                self._write(key, e)

    def get(self, key: str, *, env: EnvironmentRestrictions | None = None, holdout_ledger=None, assets=None, window=None):
        """``(payload, TaggedArtifact)`` or ``None`` on a miss. Raises :class:`CacheRefusal` for a corrupt or environment-forbidden entry (the caller recomputes and the event is logged).

        ``holdout_ledger`` (the READ-ONLY consumed-holdout ledger mapping): an entry stored under another ledger state, or under none, is refused; an entry stored under a ledger is refused to a caller
        that supplies none (omission never skips the check); the caller's ``assets`` / ``window=(start, end)`` and the scope the entry stored must both clear the consumed holdouts, and when neither
        is known the entry is refused (P25.03.02: a consumed holdout plan refuses cached results)."""
        if iv.parse_identity(key)[0] not in ("exec-v2", "exec-v3"):
            self.events.append(("foreign_key", key))                  # a legacy / other-scheme value is never a v2 hit: a plain miss
            return None
        env = env or EnvironmentRestrictions.from_environ()
        digest = None
        if holdout_ledger is not None:
            digest = holdout_ledger_digest(holdout_ledger)
            if assets is not None or window is not None:
                hits = _consumed_overlap(holdout_ledger, assets, window)
                if hits:
                    self.events.append(("holdout_consumed", key))
                    raise CacheRefusal(f"the request overlaps consumed holdout(s) {hits}: no cached result is served")
        e = self._load(key)
        if e is None:
            return None
        if self.root is not None:
            fs = e.get("file_schema", 0)
            if isinstance(fs, bool) or not isinstance(fs, int) or fs < 0 or fs > FILE_SCHEMA:
                self.events.append(("file_schema", key))
                raise CacheRefusal(f"cache entry file schema {fs!r} is not supported (this reader supports up to {FILE_SCHEMA}): refused")
            try:
                e = {**e, "payload": decode_payload(e.get("payload"))}
            except (ValueError, KeyError, TypeError):
                self.events.append(("corrupt", key))
                raise CacheRefusal("cache entry payload cannot be decoded: refused") from None
        if e.get("key") != key or _payload_hash(e.get("payload")) != e.get("payload_hash"):
            self.events.append(("corrupt", key))
            raise CacheRefusal("cache entry does not match its recorded hash: refused")
        try:
            art = inh.TaggedArtifact.from_json(json.dumps(e["artifact"]))
        except (inh.TaintError, KeyError) as exc:
            self.events.append(("bad_label", key))
            raise CacheRefusal(f"cache entry has no valid label: {exc}") from None
        if art.payload_hash != e["payload_hash"]:
            raise CacheRefusal("cache entry label belongs to another payload")
        stored = e.get("holdout_ledger")
        if digest is None and stored is not None:
            self.events.append(("ledger_omitted", key))
            raise CacheRefusal("the entry was stored under a holdout-ledger state: a caller must supply the ledger (omitting it never skips the consumed-holdout check)")
        if digest is not None and stored != digest:
            self.events.append(("ledger_changed", key))
            raise CacheRefusal("the entry was stored under another holdout-ledger state (or none): not served")
        if digest is not None:
            sc = e.get("holdout_scope")
            if sc is None and assets is None and window is None:
                self.events.append(("scope_unknown", key))
                raise CacheRefusal("the entry stored no assets / window and the caller gave none: what it covers is unknown, so it is not served (fail closed)")
            if sc is not None:
                hits = _consumed_overlap(holdout_ledger, sc["assets"], sc["window"])
                if hits:
                    self.events.append(("holdout_consumed", key))
                    raise CacheRefusal(f"the entry was computed on consumed holdout(s) {hits}: not served")
        tier = art.label.tier
        if tier == inh.FORMAL and digest is None:
            self.events.append(("ledger_required", key))
            raise CacheRefusal("a formal-tier entry is served only to a caller that supplies the consumed-holdout ledger (mandatory for the formal tier)")
        if tier == inh.EXPLORATORY and not env.exploratory_available:
            self.events.append(("floor", key))
            raise CacheRefusal("the current environment forbids exploratory results (QUANT_BENCHMARK_GATE): a cached exploratory artifact is not served")
        if tier == inh.FORMAL and not env.formal_available:
            self.events.append(("gate_lowered", key))
            raise CacheRefusal("the current environment cannot certify formal results: a cached formal artifact is not served")
        self._touch(key)
        return e["payload"], art
