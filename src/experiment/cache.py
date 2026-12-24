"""Content-addressed artifact cache whose key is the EXECUTION identity (P25.03.01 / P25.03.02 support; owner directive: cache reuse must not bypass a stricter operator floor).

The key is :func:`identity_v2.execution_identity` over every part (semantic spec, dataset hashes, code revision, dependency versions, seed, research tier, policy version, effective policy, node, input hashes).
Because the effective policy and the policy version are parts of the key, a result computed under a permissive environment is a MISS under a stricter one. As defence in depth, every hit is (1) verified against
its recorded artifact hash and (2) re-judged against the CURRENT environment: an entry whose tier the current environment forbids is refused even if its key was forged or reached by other means.

In-memory by default; ``root`` persists entries as JSON files named by key (atomic replace). It stores a JSON-able payload and its label; it never stores secrets and never writes outside ``root``.
"""

from __future__ import annotations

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
HOLDOUT_LEDGER_SCHEMA = "consumed-holdouts-v1"


class CacheRefusal(ValueError):
    """A hit that must not be served (corrupt entry, or the current environment forbids its tier)."""


def _payload_hash(payload) -> str:
    return "artifact-v1:" + hashlib.sha256(("cache-payload/v1\n" + json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)).encode("ascii")).hexdigest()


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


def _consumed_overlap(ledger: Mapping, assets, window) -> list:
    """Ids of consumed holdouts that cover any of ``assets`` inside ``window = (start, end)`` (aware instants)."""
    from ..dataplatform.temporal_v2 import to_utc_ns
    if isinstance(assets, str) or not hasattr(assets, "__iter__") or window is None or len(window) != 2:
        raise CacheRefusal("assets (a list of tickers) and window (start, end) are both required for a holdout check")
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
    """Execution-identity keyed cache. BOUNDED: at most ``max_entries`` entries (default 1024). DOCUMENTED EVICTION (deterministic, no wall clock): when a ``put`` would exceed the bound the least recently
    used UNPINNED entry is evicted (recency = a logical counter bumped by every put and every served get; ties cannot occur); ``pin(key)`` protects an entry that a run manifest references (it is never
    evicted; if every entry is pinned the ``put`` is refused rather than evicting one). A persisted cache re-reads its recency from each entry's stored ``seq``."""

    def __init__(self, root=None, *, max_entries: int = DEFAULT_MAX_ENTRIES):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise CacheRefusal("max_entries is a whole number of at least 1")
        self._mem: dict = {}
        self.max_entries = max_entries
        self.root = None if root is None else Path(root)
        self.events: list = []
        self._order: dict = {}                     # key -> recency counter
        self._pinned: set = set()
        self._tick = 0
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            for f in sorted(self.root.glob("exec-v2_*.json")):
                try:
                    e = json.loads(f.read_text(encoding="utf-8"))
                    self._order[e["key"]] = int(e.get("seq", 0))
                    self._tick = max(self._tick, int(e.get("seq", 0)))
                except (ValueError, KeyError, TypeError, OSError):
                    self.events.append(("corrupt", f.name))

    @staticmethod
    def key(**parts) -> str:
        return iv.execution_identity(**parts)

    @staticmethod
    def _check_key(key) -> str:
        if iv.parse_identity(key)[0] != "exec-v2":
            raise iv.IdentityError("a cache key is an exec-v2 execution identity: a legacy dag-v1 or another scheme is never a key")
        return key

    def _path(self, key: str) -> Path:
        self._check_key(key)
        return self.root / (key.replace(":", "_") + ".json")

    def pin(self, key: str) -> None:
        """Protect an entry referenced by a run manifest from eviction."""
        self._pinned.add(self._check_key(key))

    def pin_manifest(self, manifest) -> str:
        """Pin the execution identity a run manifest records (``manifest['identities']['execution_identity']``): an artifact a manifest references is never evicted."""
        key = manifest["identities"]["execution_identity"]
        self.pin(key)
        return key

    def unpin(self, key: str) -> None:
        self._pinned.discard(self._check_key(key))

    def __len__(self) -> int:
        return len(self._order)

    def _drop(self, key: str) -> None:
        self._mem.pop(key, None)
        self._order.pop(key, None)
        if self.root is not None:
            self._path(key).unlink(missing_ok=True)

    def evict(self, count: int = 1) -> list:
        """Evict ``count`` least recently used unpinned entries; returns the evicted keys. Never evicts a pinned entry."""
        out = []
        for _ in range(count):
            cand = sorted((t, k) for k, t in self._order.items() if k not in self._pinned)
            if not cand:
                break
            self._drop(cand[0][1])
            self.events.append(("evicted", cand[0][1]))
            out.append(cand[0][1])
        return out

    def put(self, key: str, payload, artifact: inh.TaggedArtifact, *, holdout_ledger=None) -> str:
        self._check_key(key)
        h = _payload_hash(payload)
        if artifact.payload_hash != h:
            raise CacheRefusal("the labelled artifact does not describe this payload")
        artifact.verify()
        if key not in self._order and len(self._order) >= self.max_entries:
            self.evict(len(self._order) - self.max_entries + 1)
            if len(self._order) >= self.max_entries:
                raise CacheRefusal("the cache is full and every entry is pinned by a manifest: nothing was evicted and nothing was stored")
        self._tick += 1
        entry = {"key": key, "payload": payload, "payload_hash": h, "artifact": json.loads(artifact.to_json()), "seq": self._tick,
                 "holdout_ledger": None if holdout_ledger is None else holdout_ledger_digest(holdout_ledger)}
        if self.root is not None:
            fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(entry, f, sort_keys=True)
                os.replace(tmp, self._path(key))
            except BaseException:
                Path(tmp).unlink(missing_ok=True)                # a failed write leaves no temporary file behind
                raise
        self._mem[key] = entry
        self._order[key] = self._tick
        return key

    def _load(self, key: str):
        if key in self._mem:
            return self._mem[key]
        if self.root is not None and self._path(key).exists():
            try:
                return json.loads(self._path(key).read_text(encoding="utf-8"))
            except ValueError:
                self.events.append(("corrupt", key))
                return None
        return None

    def get(self, key: str, *, env: EnvironmentRestrictions | None = None, holdout_ledger=None, assets=None, window=None):
        """``(payload, TaggedArtifact)`` or ``None`` on a miss. Raises :class:`CacheRefusal` for a corrupt or environment-forbidden entry (the caller recomputes and the event is logged).

        ``holdout_ledger`` (the READ-ONLY consumed-holdout ledger mapping): an entry stored under another ledger state is refused (a result computed before a plan was consumed is never served after it), and, with
        ``assets`` and ``window=(start, end)``, a request whose assets and window overlap a consumed holdout is refused outright (P25.03.02: a consumed holdout plan refuses cached results)."""
        if iv.parse_identity(key)[0] != "exec-v2":
            self.events.append(("foreign_key", key))                  # a legacy / other-scheme value is never a v2 hit: a plain miss
            return None
        env = env or EnvironmentRestrictions.from_environ()
        if holdout_ledger is not None:
            digest = holdout_ledger_digest(holdout_ledger)
            if assets is not None or window is not None:
                hits = _consumed_overlap(holdout_ledger, assets, window)
                if hits:
                    self.events.append(("holdout_consumed", key))
                    raise CacheRefusal(f"the request overlaps consumed holdout(s) {hits}: no cached result is served")
        else:
            digest = None
        e = self._load(key)
        if e is None:
            return None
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
        if digest is not None and e.get("holdout_ledger") != digest:
            self.events.append(("ledger_changed", key))
            raise CacheRefusal("the entry was stored under another holdout-ledger state (or none): not served")
        tier = art.label.tier
        if tier == inh.EXPLORATORY and not env.exploratory_available:
            self.events.append(("floor", key))
            raise CacheRefusal("the current environment forbids exploratory results (QUANT_BENCHMARK_GATE): a cached exploratory artifact is not served")
        if tier == inh.FORMAL and not env.formal_available:
            self.events.append(("gate_lowered", key))
            raise CacheRefusal("the current environment cannot certify formal results: a cached formal artifact is not served")
        self._tick += 1
        self._order[key] = self._tick
        return e["payload"], art
