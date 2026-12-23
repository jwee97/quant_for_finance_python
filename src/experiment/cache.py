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
from pathlib import Path

from . import identity_v2 as iv
from . import inheritance as inh
from .verdict import EnvironmentRestrictions


class CacheRefusal(ValueError):
    """A hit that must not be served (corrupt entry, or the current environment forbids its tier)."""


def _payload_hash(payload) -> str:
    return "artifact-v1:" + hashlib.sha256(("cache-payload/v1\n" + json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)).encode("ascii")).hexdigest()


class ArtifactCache:
    def __init__(self, root=None):
        self._mem: dict = {}
        self.root = None if root is None else Path(root)
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
        self.events: list = []

    @staticmethod
    def key(**parts) -> str:
        return iv.execution_identity(**parts)

    def _path(self, key: str) -> Path:
        iv.parse_identity(key)
        return self.root / (key.replace(":", "_") + ".json")

    def put(self, key: str, payload, artifact: inh.TaggedArtifact) -> str:
        h = _payload_hash(payload)
        if artifact.payload_hash != h:
            raise CacheRefusal("the labelled artifact does not describe this payload")
        artifact.verify()
        entry = {"key": key, "payload": payload, "payload_hash": h, "artifact": json.loads(artifact.to_json())}
        self._mem[key] = entry
        if self.root is not None:
            fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(entry, f, sort_keys=True)
            os.replace(tmp, self._path(key))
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

    def get(self, key: str, *, env: EnvironmentRestrictions | None = None):
        """``(payload, TaggedArtifact)`` or ``None`` on a miss. Raises :class:`CacheRefusal` for a corrupt or environment-forbidden entry (the caller recomputes and the event is logged)."""
        env = env or EnvironmentRestrictions.from_environ()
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
        tier = art.label.tier
        if tier == inh.EXPLORATORY and not env.exploratory_available:
            self.events.append(("floor", key))
            raise CacheRefusal("the current environment forbids exploratory results (QUANT_BENCHMARK_GATE): a cached exploratory artifact is not served")
        if tier == inh.FORMAL and not env.formal_available:
            self.events.append(("gate_lowered", key))
            raise CacheRefusal("the current environment cannot certify formal results: a cached formal artifact is not served")
        return e["payload"], art
