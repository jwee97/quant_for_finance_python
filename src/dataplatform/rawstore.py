"""Append-only, content-addressed store of raw provider responses (PHASE_II P24.02.01).

A response is stored byte for byte as received, BEFORE anything parses it, under its SHA-256 (``objects/<aa>/<sha256>``, mode 0444). A second ``put`` of identical bytes is idempotent (the same object, a new
fetch record). Every ``put`` also writes one immutable fetch record (``fetches/<fetch_id>.json``): provider, dataset, endpoint and parameters with secrets redacted, ``retrieved_at`` (through
:mod:`src.utils.timeparse`), HTTP status, body hash and size, the ORIGIN CLASS and the licence reference taken from the registry (never from the caller), and a hash of the record itself.

Rules that the tests attack
---------------------------
* write-once: an object or a fetch record is created with an exclusive link and never rewritten. There is no update and no delete method on this class; a path that is modified or removed behind its back is
  found by :meth:`RawStore.audit` (object whose bytes no longer hash to its name, fetch record whose own hash does not match, a record pointing at a missing object, a stray file, a left-over temporary file).
* :meth:`RawStore.get` re-hashes and refuses a mismatch (``RawStoreCorruption``).
* the provider and dataset must be registry rows (:mod:`src.dataplatform.registry`); the origin class (historical / live observation / user provided / synthetic) is the row's, so a synthetic response cannot be
  stored as historical.
* a configured secret (the row's credential variable, plus any ``secrets=`` given) and common credential parameter names (``key``, ``token``, ``apikey``, ``signature`` ...) never reach the metadata:
  :func:`src.utils.providers.redact` replaces the value with ``***``, and the finished record is checked once more before it is written.
* an export or bundle of stored responses is refused unless every object's licence is verified and permits redistribution (:meth:`RawStore.export_bundle`).

Limits (KNOWN_LIMITATIONS): the body is kept as received, so a provider that echoed a secret in its body would keep it in the store; the store is tamper-EVIDENT (hashes), not tamper-proof (a file owner can
rewrite both an object and its name); response headers other than the content type are not kept; no compression.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib import parse

from ..utils.providers import read_secret, redact
from ..utils.timeparse import parse_time
from . import registry
from .temporal import RAWSTORE as _RAWSTORE_PROFILE
from .temporal import TemporalRecord, iso_ms, normalise_utc

SCHEMA = 1
SECRET_PARAMS = re.compile(r"(?i)(^|[_-])(api[_-]?key|key|token|secret|password|passwd|signature|sig|auth|authorization|access[_-]?token|bearer)($|[_-])")
TEMPORAL_FIELDS = ("event_time", "valid_time", "publication_time", "known_time", "available_at", "revision", "ingestion_time")
SHA = re.compile(r"[0-9a-f]{64}")


class RawStoreError(ValueError):
    """A request the store refuses (unknown provider, bad hash, overwrite attempt, secret in the metadata)."""


class RawStoreCorruption(RawStoreError):
    """Stored bytes or a record no longer match their hash."""


def sha256_hex(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True)
class FetchRecord:
    schema: int
    fetch_id: str
    provider: str
    dataset: str
    origin: str
    endpoint: str
    params: dict
    retrieved_at: str
    http_status: int
    content_type: str
    sha256: str
    size: int
    licence_ref: dict
    record_sha256: str
    temporal: dict | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class RawStore:
    """``RawStore(root)``: objects and fetch records under ``root``. Creating the object does not create the directory until the first ``put``."""

    def __init__(self, root):
        self.root = Path(root)

    # ------------------------------------------------------------------------------------------------------------------ paths
    def _obj(self, sha: str) -> Path:
        if not SHA.fullmatch(str(sha)):
            raise RawStoreError("a content address is 64 lowercase hex characters (sha256)")
        return self.root / "objects" / sha[:2] / sha

    def _fetch(self, fid: str) -> Path:
        if not SHA.fullmatch(str(fid)):
            raise RawStoreError("a fetch id is 64 lowercase hex characters")
        return self.root / "fetches" / f"{fid}.json"

    # ------------------------------------------------------------------------------------------------------------------ write-once primitive
    @staticmethod
    def _create(path: Path, data: bytes) -> bool:
        """Create ``path`` with ``data`` unless it exists. Returns True when created, False when it already existed. The bytes are written to a temporary file and linked into place (atomic, exclusive)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".tmp-{uuid.uuid4().hex}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(tmp, path)
                return True
            except FileExistsError:
                return False
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass

    # ------------------------------------------------------------------------------------------------------------------ put
    def put(self, body: bytes, *, provider: str, dataset: str, endpoint: str, retrieved_at: object, params: dict | None = None, http_status: int = 200, content_type: str = "", secrets: tuple = (), temporal: dict | None = None) -> FetchRecord:
        """Store ``body`` exactly as received and its fetch record. ``retrieved_at`` is required (the store never reads the wall clock). Returns the record; ``record.sha256`` is the content address."""
        if not isinstance(body, (bytes, bytearray)):
            raise RawStoreError("the body is bytes exactly as received (decode and parse AFTER storing)")
        body = bytes(body)
        row = registry.get(provider, dataset)
        when = parse_time(retrieved_at, "retrieved_at", RawStoreError)
        if isinstance(http_status, bool) or not isinstance(http_status, int) or not 100 <= http_status <= 599:
            raise RawStoreError("http_status must be an integer HTTP status code")
        temporal_rec = self._temporal(temporal, when)
        secret_values = [s for s in (*secrets, read_secret(row.credential_env) if row.credential_env else "") if s]
        meta_endpoint, meta_params = self._redact_request(endpoint, params or {}, secret_values)
        sha = sha256_hex(body)
        record = {"schema": SCHEMA, "provider": provider, "dataset": dataset, "origin": row.origin, "endpoint": meta_endpoint, "params": meta_params, "retrieved_at": when.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
                  "http_status": http_status, "content_type": str(content_type)[:120], "sha256": sha, "size": len(body), "licence_ref": registry.licence_ref(provider, dataset)}
        if temporal_rec:
            record["temporal"] = temporal_rec
        self._check_no_secret(_canon(record), secret_values)
        fetch_id = sha256_hex(_canon(record).encode())
        record["fetch_id"] = fetch_id
        record["record_sha256"] = sha256_hex(_canon({k: v for k, v in record.items() if k != "record_sha256"}).encode())
        obj = self._obj(sha)
        if not self._create(obj, body):
            if sha256_hex(obj.read_bytes()) != sha:                                              # identical bytes: idempotent; a stored object that no longer matches its name is corruption, not a duplicate
                raise RawStoreCorruption(f"object {sha} exists but its bytes do not hash to its name: refusing to continue")
        self._create(self._fetch(fetch_id), (json.dumps(record, sort_keys=True, indent=1) + "\n").encode())
        return FetchRecord(**record)

    @staticmethod
    def _temporal(temporal: dict | None, received) -> dict:
        """The optional time facts of a response, kept SEPARATE (never conflated; OD-01): ``event_time`` (when the thing happened), ``valid_time`` (the period it describes), ``publication_time`` (when the source published
        it), ``known_time`` / ``available_at`` (when a user of the source could know it), ``revision`` (a label or number), ``ingestion_time`` (when this platform wrote it). The RECEIPT time is ``retrieved_at``. Impossible
        orders are refused: a response cannot be received before it was published, nor be available before it was published."""
        if not temporal:
            return {}
        unknown = set(temporal) - set(TEMPORAL_FIELDS)
        if unknown:
            raise RawStoreError(f"unknown temporal field(s) {sorted(unknown)}; allowed: {TEMPORAL_FIELDS}")
        out, parsed, revision = {}, {}, None
        for k, v in temporal.items():
            if v is None:
                continue
            if k == "revision":
                if isinstance(v, bool) or not isinstance(v, (int, str)):
                    raise RawStoreError("revision is an integer or a label")
                out[k] = revision = v
                continue
            parsed[k] = normalise_utc(v, k, RawStoreError, naive="utc")              # the canonical normaliser (src.dataplatform.temporal); a naive time is read as UTC here, as it always was
            out[k] = iso_ms(parsed[k])
        record = TemporalRecord(receipt_time=normalise_utc(received, "retrieved_at", RawStoreError, naive="utc"), event_time=parsed.get("event_time"), valid_time=parsed.get("valid_time"),
                                publication_time=parsed.get("publication_time"), known_time=parsed.get("known_time"), available_time=parsed.get("available_at"),
                                ingestion_time=parsed.get("ingestion_time"), revision_id=revision)
        record.validate(_RAWSTORE_PROFILE, RawStoreError)                                # the three order checks of the contract's RAWSTORE profile, same refusals and wording as before
        return out

    @staticmethod
    def _check_no_secret(text: str, secrets) -> None:
        for s in secrets:
            if len(s) >= 6 and (s in text or parse.quote(s, safe="") in text):
                raise RawStoreError("a configured secret would reach the stored metadata: refused")

    @staticmethod
    def _redact_request(endpoint: str, params: dict, secrets) -> tuple[str, dict]:
        """The endpoint (query string included) and parameters with every secret value and every credential-named parameter replaced by ``***``."""
        if not isinstance(params, dict):
            raise RawStoreError("params is a mapping")
        split = parse.urlsplit(str(endpoint))
        query = parse.parse_qsl(split.query, keep_blank_values=True)
        clean_q = [(k, "***" if SECRET_PARAMS.search(k) else v) for k, v in query]
        userinfo = split.netloc.rsplit("@", 1)
        netloc = userinfo[-1] if len(userinfo) == 2 else split.netloc                              # credentials in the URL (user:pass@host) are dropped
        ep = parse.urlunsplit((split.scheme, netloc, split.path, parse.urlencode(clean_q, safe="*"), ""))
        ep = redact(ep, *secrets)
        return ep, RawStore._redact_params(params, secrets)

    @staticmethod
    def _redact_params(params: dict, secrets, depth: int = 0) -> dict:
        """Credential-named keys at ANY depth (dicts, lists, tuples) are masked; other scalars keep the historical encoding (numbers/None as they are, anything else ``redact(str(v))``), so hashes of non-secret params are unchanged."""
        if depth > 20:
            raise RawStoreError("params are nested too deeply")

        def value(v):
            if isinstance(v, dict):
                return RawStore._redact_params(v, secrets, depth + 1)
            if isinstance(v, (list, tuple)):
                return [value(x) for x in v]
            return v if isinstance(v, (int, float, bool)) or v is None else redact(str(v), *secrets)
        return {redact(str(k), *secrets): ("***" if SECRET_PARAMS.search(str(k)) else value(v)) for k, v in params.items()}

    # ------------------------------------------------------------------------------------------------------------------ read
    def get(self, sha256: str) -> bytes:
        """The stored bytes, re-hashed: a mismatch raises :class:`RawStoreCorruption`."""
        p = self._obj(sha256)
        if not p.is_file():
            raise RawStoreError(f"no object {sha256}")
        body = p.read_bytes()
        if sha256_hex(body) != sha256:
            raise RawStoreCorruption(f"object {sha256} no longer hashes to its name (the file was changed after it was stored)")
        return body

    def exists(self, sha256: str) -> bool:
        return self._obj(sha256).is_file()

    def record(self, fetch_id: str) -> FetchRecord:
        p = self._fetch(fetch_id)
        if not p.is_file():
            raise RawStoreError(f"no fetch record {fetch_id}")
        data = json.loads(p.read_text(encoding="utf-8"))
        self._verify_record(data, fetch_id)
        return FetchRecord(**data)

    @staticmethod
    def _verify_record(data: dict, fetch_id: str) -> None:
        body = {k: v for k, v in data.items() if k != "record_sha256"}
        if sha256_hex(_canon(body).encode()) != data.get("record_sha256"):
            raise RawStoreCorruption(f"fetch record {fetch_id} no longer matches its own hash")
        if data.get("fetch_id") != fetch_id:
            raise RawStoreCorruption(f"fetch record {fetch_id} carries another id")

    def records(self, provider: str | None = None, dataset: str | None = None) -> list[FetchRecord]:
        d = self.root / "fetches"
        out = []
        for p in sorted(d.glob("*.json")) if d.is_dir() else []:
            r = self.record(p.stem)
            if (provider is None or r.provider == provider) and (dataset is None or r.dataset == dataset):
                out.append(r)
        return sorted(out, key=lambda r: (r.retrieved_at, r.fetch_id))

    # ------------------------------------------------------------------------------------------------------------------ audit
    def audit(self) -> dict:
        """The integrity audit: every object hashes to its name, every fetch record matches its own hash and points at an existing object whose size agrees, nothing else is in the store. Read-only."""
        problems: list[dict] = []
        objects, fetches, referenced = 0, 0, set()

        def bad(kind: str, path: Path, detail: str) -> None:
            problems.append({"kind": kind, "path": str(path.relative_to(self.root)) if self.root in path.parents else str(path), "detail": detail})
        if self.root.is_dir():
            for p in sorted(self.root.rglob("*")):
                if p.is_dir():
                    continue
                rel = p.relative_to(self.root).parts
                if p.name.startswith(".tmp-"):
                    bad("temporary_file", p, "a left-over temporary file (an interrupted write)")
                elif rel[0] == "objects" and len(rel) == 3 and SHA.fullmatch(p.name) and rel[1] == p.name[:2]:
                    objects += 1
                    if sha256_hex(p.read_bytes()) != p.name:
                        bad("object_corrupt", p, "the bytes no longer hash to the object's name")
                elif rel[0] == "fetches" and len(rel) == 2 and p.suffix == ".json" and SHA.fullmatch(p.stem):
                    fetches += 1
                    try:
                        data = json.loads(p.read_text(encoding="utf-8"))
                        if not isinstance(data, dict):
                            bad("record_malformed", p, f"valid JSON but a {type(data).__name__}, not a fetch record (an object)")
                            continue
                        self._verify_record(data, p.stem)
                    except RawStoreCorruption as error:
                        bad("record_corrupt", p, str(error))
                        continue
                    except (ValueError, OSError) as error:
                        bad("record_unreadable", p, str(error))
                        continue
                    if not isinstance(data, dict) or not isinstance(data.get("sha256"), str) or not SHA.fullmatch(data["sha256"]) or isinstance(data.get("size"), bool) or not isinstance(data.get("size"), int):
                        bad("record_malformed", p, "valid JSON but not a fetch record (an object with a hex sha256 and an integer size)")
                        continue
                    referenced.add(data["sha256"])
                    obj = self._obj(data["sha256"])
                    if not obj.is_file():
                        bad("object_missing", p, f"points at object {data['sha256']}, which is not stored")
                    elif obj.stat().st_size != data["size"]:
                        bad("size_mismatch", p, f"records {data['size']} bytes, the object has {obj.stat().st_size}")
                    if data.get("provider") and f"{data['provider']}/{data['dataset']}" not in {r.key for r in registry.ROWS}:
                        bad("unknown_provider", p, f"{data['provider']}/{data['dataset']} is not a registry row")
                else:
                    bad("stray_file", p, "not an object, a fetch record or a temporary file of this store")
            for sha in sorted({p.name for p in (self.root / "objects").rglob("*") if p.is_file() and SHA.fullmatch(p.name)} - referenced):
                problems.append({"kind": "orphan_object", "path": f"objects/{sha[:2]}/{sha}", "detail": "no fetch record refers to this object (not an error by itself: a put writes the object first)"})
        errors = [p for p in problems if p["kind"] != "orphan_object"]
        return {"root": str(self.root), "objects": objects, "fetch_records": fetches, "problems": problems, "ok": not errors, "errors": len(errors)}

    # ------------------------------------------------------------------------------------------------------------------ export
    def export_bundle(self, destination: str | Path, fetch_ids: list[str] | None = None) -> dict:
        """Copy stored responses and their fetch records into ``destination`` for sharing. Refused (``LicenceError``, nothing written) unless EVERY selected record's licence is verified and permits redistribution."""
        recs = [self.record(f) for f in fetch_ids] if fetch_ids is not None else self.records()
        for r in recs:
            registry.licence_gate("redistribution", r.provider, r.dataset)                      # the central gate: unknown is denied, a quarantined dataset is never exported
        dest = Path(destination)
        n = 0
        for r in recs:
            body = self.get(r.sha256)
            RawStore(dest)._create(RawStore(dest)._obj(r.sha256), body)
            RawStore(dest)._create(RawStore(dest)._fetch(r.fetch_id), self._fetch(r.fetch_id).read_bytes())
            n += 1
        return {"destination": str(dest), "records": n}
