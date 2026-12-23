"""Operator identity, short-lived single-use signed authorisations, an atomic consumed-token store and a tamper-evident audit log (S15.2.28, owner decision of Dec 22).

This is the security core of the signed-token OPERATIONAL route (:mod:`.signalroute`). It is deliberately small and has no dependency on the labs.

What the webapp had: a per-start page token (``X-Token``, handed to every page that loads) and an optional shared access code. Neither names a person, so neither can bind an authorisation to one. This module adds

* **Operator identity** (:class:`Directory`): named operators with a role (``viewer`` < ``operator`` < ``admin``) read from a JSON file whose path is in ``QUANT_OPERATORS_FILE``. The file holds only the SHA-256
  of each operator's API key (a key is 24+ random characters, so a plain hash is enough; it is not a password). The key is presented as ``Authorization: Bearer <key>``, compared in constant time against every
  entry, and never logged or returned. The file is refused when it is readable by group or others (mode & 0o077) or malformed: the route is then not configured and every request is refused (fail closed).
* **A keyring** (:class:`Keyring`): HMAC-SHA256 signing keys with ids (``kid``) read from the JSON file in ``QUANT_AUTHZ_KEYS_FILE`` ({"active": "k2", "keys": {"k1": "<hex>", "k2": "<hex>"}}, each key at
  least 32 random bytes). New tokens are signed with the active key; a token verifies under the key its ``kid`` names, so keys rotate by adding a key, making it active, and later deleting the old one (every
  token signed with a deleted key is refused). No key is ever hardcoded, returned to a client, written to the audit log or put in an error message. No keyring: the route does not start.
* **Tokens** (:func:`issue_token`, :func:`verify_token`): ``qa1.<kid>.<payload>.<signature>`` (base64url). The payload binds the operator, the operation, the SHA-256 of the exact parameters, the resources
  affected, the SHA-256 of the dry-run result the operator saw, the SHA-256 of the underlying state at that moment, a random token id, the issue time and the expiry (at most ``MAX_TTL`` seconds).
* **A store** (:class:`Store`, SQLite in WAL mode under ``<root>/data/user/authz``): every dry run, every issued token and its consumption. Consuming a token is ONE ``UPDATE ... WHERE status='issued'``
  inside ``BEGIN IMMEDIATE``: exactly one of any number of concurrent attempts, in this process or others, sees ``rowcount == 1``.
* **An audit log** (:class:`AuditLog`): one JSON line per event (dry run, issue, refusal with reason, consumption, outcome) with the operator, the hashes, a link to the previous entry's hash and an HMAC of the
  entry under the signing key; written under an exclusive ``flock`` so processes cannot interleave. :meth:`AuditLog.verify` finds an edited, removed, reordered or forged entry. If the log cannot be written,
  the operation is refused.

LIMITS (stated, not hidden): this is a minimal mechanism for one local webapp with a handful of named operators, not an identity provider. There is no TLS requirement here (the server's own TLS option is
what protects the key in transit off the loopback interface), no per-IP rate limiting of wrong keys, and no second factor; an attacker who can read the key file, the keyring or the process memory, or who can
run code in the server process, defeats every control in this module; a log truncated at its end (entries removed from the tail) is only detectable against an externally kept copy of the last hash (the status
view shows it); ``flock`` makes the log and the locks Linux/macOS only. The page token (``X-Token``) is still required by the server for every API request and is NOT an operator credential.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from collections.abc import Iterator
from typing import IO
from pathlib import Path

from ..utils.timeparse import parse_time
from . import reqctx
from .api import ApiError

OPERATORS_ENV = "QUANT_OPERATORS_FILE"
KEYS_ENV = "QUANT_AUTHZ_KEYS_FILE"
ROLES = {"viewer": 1, "operator": 2, "admin": 3}
MAX_TTL = 600                       # seconds: the longest a token may live, whatever the issuer asks
DEFAULT_TTL = 300
DRYRUN_MAX_AGE = 900                # a dry run older than this must be repeated before a token is issued
MAX_TOKEN_CHARS = 8192
MIN_KEY_BYTES = 32
OPERATOR_RE = re.compile(r"[a-z][a-z0-9_.-]{1,31}\Z")
KID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}\Z")
TOKEN_RE = re.compile(r"qa1\.([A-Za-z0-9][A-Za-z0-9_-]{0,31})\.([A-Za-z0-9_-]{8,6000})\.([A-Za-z0-9_-]{43})\Z")
KEY_CHARS = re.compile(r"[\x21-\x7e]{24,200}\Z")


class AuthzError(ApiError):
    """A refusal of the authorisation machinery; ``http_status`` is what the server answers (401 no or wrong credential, 403 not allowed or the route is not configured, 409 stale or replayed, 503 the audit log or token store is unavailable)."""

    def __init__(self, message: str, status: int = 403, code: str = "refused"):
        super().__init__(message)
        self.http_status, self.code = status, code


def canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_json(obj: object) -> str:
    return hashlib.sha256(canonical(obj).encode("ascii")).hexdigest()


def hash_api_key(key: str) -> str:
    """The value to put in the operators file for ``key`` (``python -c "from src.webapp.authz import hash_api_key; print(hash_api_key('...'))"``)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _utc_text(t: datetime) -> str:
    if not isinstance(t, datetime) or t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("the token clock needs a timezone-aware datetime: a naive one would be read in the process time zone")
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_secret_json(path: str, what: str) -> dict:
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        raise AuthzError(f"{what} file is not readable", 403, "not_configured") from None
    if st.st_mode & 0o077:
        raise AuthzError(f"{what} file is readable by group or others (mode {st.st_mode & 0o777:o}): make it owner-only (chmod 600); the route stays closed", 403, "not_configured")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise AuthzError(f"{what} file is not valid JSON", 403, "not_configured") from None
    if not isinstance(data, dict):
        raise AuthzError(f"{what} file must hold a JSON object", 403, "not_configured")
    return data


class Directory:
    """The named operators and their roles."""

    def __init__(self, entries: dict[str, tuple[str, bytes]]):
        self._entries = entries                                   # operator -> (role, sha256 digest of the key)

    @classmethod
    def load(cls) -> "Directory":
        path = os.environ.get(OPERATORS_ENV, "").strip()
        if not path:
            raise AuthzError(f"no operators are configured: set {OPERATORS_ENV} to an owner-only JSON file of operators; the signed-authorisation route is closed", 403, "not_configured")
        data = _read_secret_json(path, "the operators")
        rows = data.get("operators")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 50:
            raise AuthzError("the operators file needs 'operators': a list of 1 to 50 entries", 403, "not_configured")
        entries: dict[str, tuple[str, bytes]] = {}
        digests: set[bytes] = set()
        for r in rows:
            if not isinstance(r, dict) or set(r) - {"operator", "role", "key_sha256"}:
                raise AuthzError("an operators entry takes only operator, role and key_sha256", 403, "not_configured")
            name, role, digest = r.get("operator"), r.get("role"), r.get("key_sha256")
            if not isinstance(name, str) or not OPERATOR_RE.match(name) or name in entries or role not in ROLES or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise AuthzError("an operators entry is malformed (operator name, role, 64 hex digits of the key's SHA-256, no duplicates)", 403, "not_configured")
            raw = bytes.fromhex(digest)
            if raw in digests:
                raise AuthzError("two operators share one key", 403, "not_configured")
            digests.add(raw)
            entries[name] = (role, raw)
        return cls(entries)

    def authenticate(self, authorization: str) -> tuple[str, str]:
        """``(operator, role)`` for an ``Authorization: Bearer <key>`` header, or an :class:`AuthzError` 401."""
        if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
            raise AuthzError("no operator credential: send 'Authorization: Bearer <your operator key>'", 401, "no_credential")
        key = authorization[len("Bearer "):]
        if not KEY_CHARS.match(key):
            raise AuthzError("the operator credential is not valid", 401, "bad_credential")
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        found = None
        for name, (role, stored) in self._entries.items():                      # every entry is compared: the time does not depend on which one matches
            if hmac.compare_digest(digest, stored):
                found = (name, role)
        if found is None:
            raise AuthzError("the operator credential is not valid", 401, "bad_credential")
        return found


class Keyring:
    """HMAC signing keys by id; ``active`` signs, any listed key verifies."""

    def __init__(self, active: str, keys: dict[str, bytes]):
        self.active, self._keys = active, keys

    @classmethod
    def load(cls) -> "Keyring":
        path = os.environ.get(KEYS_ENV, "").strip()
        if not path:
            raise AuthzError(f"no signing key is configured: set {KEYS_ENV} to an owner-only JSON file {{'active': id, 'keys': {{id: hex}}}}; the signed-authorisation route is closed", 403, "not_configured")
        data = _read_secret_json(path, "the signing keys")
        keys_raw, active = data.get("keys"), data.get("active")
        if not isinstance(keys_raw, dict) or not 1 <= len(keys_raw) <= 8 or not isinstance(active, str) or active not in keys_raw:
            raise AuthzError("the signing keys file needs 'keys' (1 to 8 entries) and an 'active' id that is one of them", 403, "not_configured")
        keys: dict[str, bytes] = {}
        for kid, hexkey in keys_raw.items():
            if not isinstance(kid, str) or not KID_RE.match(kid) or not isinstance(hexkey, str) or not re.fullmatch(r"[0-9a-fA-F]{%d,256}" % (2 * MIN_KEY_BYTES), hexkey):
                raise AuthzError(f"signing key {str(kid)[:20]!r} is malformed (id of letters, digits, '_' '-'; at least {MIN_KEY_BYTES} bytes as hex)", 403, "not_configured")
            keys[kid] = bytes.fromhex(hexkey)
        if len(set(keys.values())) != len(keys):
            raise AuthzError("two signing key ids hold the same key", 403, "not_configured")
        return cls(active, keys)

    def get(self, kid: str) -> bytes | None:
        return self._keys.get(kid)

    def mac(self, kid: str, label: bytes, data: bytes) -> str:
        key = self._keys[kid]
        return hmac.new(key, label + b"|" + data, hashlib.sha256).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------- tokens
def issue_token(keyring: Keyring, *, operator: str, op: str, params_sha256: str, resources: list[str], dry_run_sha256: str, state_sha256: str, now: datetime, ttl: int = DEFAULT_TTL) -> tuple[str, dict]:
    ttl = max(1, min(int(ttl), MAX_TTL))
    payload = {"v": 1, "jti": secrets.token_hex(16), "operator": operator, "op": op, "params_sha256": params_sha256, "resources": sorted(resources), "dry_run_sha256": dry_run_sha256,
               "state_sha256": state_sha256, "iat": _utc_text(now), "exp": _utc_text(now + timedelta(seconds=ttl))}
    body = _b64(canonical(payload).encode("ascii"))
    sig = _b64(bytes.fromhex(keyring.mac(keyring.active, b"qa1|" + keyring.active.encode(), body.encode("ascii"))))
    return f"qa1.{keyring.active}.{body}.{sig}", payload


def verify_token(keyring: Keyring, token: object, now: datetime) -> dict:
    """The payload of a token this keyring signed that has not expired; an :class:`AuthzError` (with the reason) for anything else. The binding to operator, operation, parameters, state and the single use are
    checked by the caller (:class:`.signalroute.SignalRoute`)."""
    if not isinstance(token, str) or not token:
        raise AuthzError("no authorisation token", 401, "no_token")
    if len(token) > MAX_TOKEN_CHARS or not token.isascii():
        raise AuthzError("the authorisation token is malformed", 401, "malformed_token")
    m = TOKEN_RE.match(token)
    if m is None:
        raise AuthzError("the authorisation token is malformed", 401, "malformed_token")
    kid, body, sig = m.groups()
    if keyring.get(kid) is None:
        raise AuthzError("the authorisation token was signed with a key that is no longer accepted: ask for a new one", 401, "unknown_key")
    want = keyring.mac(kid, b"qa1|" + kid.encode(), body.encode("ascii"))
    try:
        got = _unb64(sig).hex()
    except ValueError:
        raise AuthzError("the authorisation token is malformed", 401, "malformed_token") from None
    if not hmac.compare_digest(want.encode("ascii"), got.encode("ascii")):
        raise AuthzError("the authorisation token's signature is not valid", 401, "bad_signature")
    try:
        payload = json.loads(_unb64(body).decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        raise AuthzError("the authorisation token is malformed", 401, "malformed_token") from None
    need = {"v", "jti", "operator", "op", "params_sha256", "resources", "dry_run_sha256", "state_sha256", "iat", "exp"}
    if not isinstance(payload, dict) or set(payload) != need or payload["v"] != 1 or not isinstance(payload["jti"], str) or not re.fullmatch(r"[0-9a-f]{32}", payload["jti"]) \
            or not isinstance(payload["resources"], list):
        raise AuthzError("the authorisation token is malformed", 401, "malformed_token")
    try:
        iat, exp = parse_time(payload["iat"], "token iat"), parse_time(payload["exp"], "token exp")
    except ValueError:
        raise AuthzError("the authorisation token is malformed", 401, "malformed_token") from None
    t = parse_time(_utc_text(now), "now")
    if (exp - iat).total_seconds() > MAX_TTL or exp <= iat:
        raise AuthzError("the authorisation token has an invalid lifetime", 401, "bad_lifetime")
    if t >= exp:
        raise AuthzError(f"the authorisation token expired at {payload['exp']}: run the dry run again", 401, "expired")
    if iat > t + timedelta(seconds=5):
        raise AuthzError("the authorisation token is dated in the future", 401, "future_token")
    payload["kid"] = kid
    return payload


def open_private(path: str | Path, mode: str = "a+") -> IO[str]:
    """Open ``path`` creating it 0600 whatever the umask (os.open with a mode, then chmod in case it existed looser)."""
    flags = {"a+": os.O_RDWR | os.O_CREAT | os.O_APPEND, "w": os.O_WRONLY | os.O_CREAT | os.O_EXCL}[mode]
    fd = os.open(path, flags, 0o600)
    with contextlib.suppress(OSError):
        os.fchmod(fd, 0o600)
    return os.fdopen(fd, mode if mode == "a+" else "w", encoding="ascii" if mode == "w" else None)


def harden_tree(directory: str | Path) -> int:
    """Tighten every directory under ``directory`` to 0700 and every file to 0600 (a copy or a restore may have loosened them); returns how many were changed."""
    n = 0
    root = Path(directory)
    if not root.exists():
        return 0
    for p in [root, *root.rglob("*")]:
        try:
            want = 0o700 if p.is_dir() else 0o600
            if p.stat().st_mode & 0o777 != want and not p.is_symlink():
                os.chmod(p, want)
                n += 1
        except OSError:
            continue
    return n


def private_dir(path: str | Path) -> None:
    """Create ``path`` (and missing parents) and make it owner-only (0700)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(p, 0o700)


# ---------------------------------------------------------------------------------------------------------------------------------- store
class Store:
    """SQLite (WAL) store of dry runs and tokens. Every method opens its own connection, so threads and processes can use one file."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        private_dir(self.dir)
        self.path = self.dir / "authz.sqlite"
        if not self.path.exists():                                              # created owner-only BEFORE sqlite opens it (the -wal/-shm files take the main file's mode)
            os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o600))
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS dryruns (dry_run_sha256 TEXT, operator TEXT, op TEXT, params_sha256 TEXT, state_sha256 TEXT, at_epoch REAL)")
            c.execute("CREATE INDEX IF NOT EXISTS dryruns_i ON dryruns(dry_run_sha256, operator)")
            c.execute("CREATE TABLE IF NOT EXISTS tokens (jti TEXT PRIMARY KEY, operator TEXT NOT NULL, op TEXT NOT NULL, params_sha256 TEXT NOT NULL, dry_run_sha256 TEXT NOT NULL, "
                      "state_sha256 TEXT NOT NULL, issued_epoch REAL NOT NULL, exp_epoch REAL NOT NULL, status TEXT NOT NULL, consumed_epoch REAL, outcome TEXT)")

    @contextlib.contextmanager
    def _conn(self):
        c = sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
        try:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA busy_timeout=30000")
            yield c
        finally:
            c.close()

    def record_dry_run(self, dry: str, operator: str, op: str, params_sha: str, state_sha: str, epoch_seconds: float) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO dryruns VALUES (?,?,?,?,?,?)", (dry, operator, op, params_sha, state_sha, epoch_seconds))

    def has_dry_run(self, dry: str, operator: str, op: str, params_sha: str, now: float) -> bool:
        with self._conn() as c:
            row = c.execute("SELECT 1 FROM dryruns WHERE dry_run_sha256=? AND operator=? AND op=? AND params_sha256=? AND at_epoch>=? AND at_epoch<=? LIMIT 1",
                            (dry, operator, op, params_sha, now - DRYRUN_MAX_AGE, now + 5)).fetchone()
        return row is not None

    def record_token(self, p: dict, issued: float, expires: float) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO tokens VALUES (?,?,?,?,?,?,?,?,?,?,?)", (p["jti"], p["operator"], p["op"], p["params_sha256"], p["dry_run_sha256"], p["state_sha256"], issued, expires, "issued", None, None))

    def consume(self, jti: str, operator: str, now: float) -> str:
        """Atomic check-and-set: ``'consumed'`` for exactly one caller; ``'unknown'`` (never issued here or issued to another operator) or ``'replayed'`` otherwise."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                cur = c.execute("UPDATE tokens SET status='consumed', consumed_epoch=? WHERE jti=? AND operator=? AND status='issued' AND exp_epoch>?", (now, jti, operator, now))
                if cur.rowcount == 1:
                    c.execute("COMMIT")
                    return "consumed"
                row = c.execute("SELECT status FROM tokens WHERE jti=? AND operator=?", (jti, operator)).fetchone()
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise
        return "unknown" if row is None else ("replayed" if row[0] == "consumed" else "expired")

    def status(self, jti: str, operator: str) -> str | None:
        """A read-only peek (the decision is :meth:`consume`): ``'issued'``, ``'consumed'`` or ``None`` for a token this store does not know under this operator."""
        with self._conn() as c:
            row = c.execute("SELECT status FROM tokens WHERE jti=? AND operator=?", (jti, operator)).fetchone()
        return None if row is None else row[0]

    def set_outcome(self, jti: str, outcome: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE tokens SET outcome=? WHERE jti=?", (outcome[:200], jti))

    def counts(self) -> dict:
        with self._conn() as c:
            return {r[0]: r[1] for r in c.execute("SELECT status, COUNT(*) FROM tokens GROUP BY status")}


# ---------------------------------------------------------------------------------------------------------------------------------- audit log
class AuditLog:
    """Append-only JSONL with a hash chain and an HMAC per entry (see the module docstring)."""

    GENESIS = "0" * 64
    FIELDS = ("seq", "at", "event", "operator", "role", "op", "reason", "params_sha256", "dry_run_sha256", "state_sha256", "jti", "resources", "detail", "prev", "kid")

    def __init__(self, directory: Path):
        self.path = Path(directory) / "audit.jsonl"
        self.lock_path = Path(directory) / "audit.lock"
        private_dir(directory)

    @contextlib.contextmanager
    def _locked(self):
        with open_private(self.lock_path) as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _last(self) -> tuple[int, str]:
        if not self.path.exists():
            return 0, self.GENESIS
        e = self._tail_entry()
        return (0, self.GENESIS) if e is None else (int(e["seq"]), str(e["hash"]))

    def _tail_entry(self) -> dict | None:
        """The last entry, read from the END of the file (O(1) in the log's length for any entry under the chunk size; falls back to a full scan for a longer line)."""
        if not self.path.exists():
            return None
        size = self.path.stat().st_size
        chunk = 1 << 16
        with open(self.path, "rb") as fh:
            while True:
                start = max(0, size - chunk)
                fh.seek(start)
                data = fh.read(size - start).rstrip(b"\n")
                cut = data.rfind(b"\n")
                if cut >= 0 or start == 0:
                    last = data[cut + 1:]
                    break
                chunk *= 4
        if not last.strip():
            return None
        return json.loads(last)

    def head(self) -> dict:
        """``{'entries': seq of the last entry, 'last_hash'}`` without reading the log: what a status view and an execute response may show cheaply (the anchor to keep elsewhere)."""
        e = self._tail_entry()
        return {"entries": 0 if e is None else int(e["seq"]), "last_hash": self.GENESIS if e is None else str(e["hash"])}

    def append(self, keyring: Keyring | None, event: str, *, at: object, operator: str | None = None, role: str | None = None, op: str | None = None, reason: str = "", params_sha256: str = "",
               dry_run_sha256: str = "", state_sha256: str = "", jti: str = "", resources: list | None = None, detail: str = "") -> dict:
        stamp = parse_time(at, "audit time").strftime("%Y-%m-%dT%H:%M:%SZ")               # strict: a number or 'now' is not a time (utils.timeparse)
        with self._locked():
            seq, prev = self._last()
            tail = self._tail_entry()
            if keyring is not None and tail is not None and tail.get("kid") not in (None, keyring.active) and keyring.get(str(tail["kid"])) is not None:
                # The active key changed while the previous key is still in the keyring: record the rotation, signed by the NEW key, so that the old key id can later be removed without its entries becoming
                # unverifiable (an unknown key id is a verification failure unless a rotation record names it as retired).
                rot = self._emit(keyring, seq + 1, prev, stamp, "key_rotation", detail=f"retired={tail['kid']};active={keyring.active}", reason="the active signing key changed")
                seq, prev = seq + 1, rot["hash"]
            return self._emit(keyring, seq + 1, prev, stamp, event, operator=operator, role=role, op=op, reason=reason, params_sha256=params_sha256, dry_run_sha256=dry_run_sha256,
                              state_sha256=state_sha256, jti=jti, resources=resources, detail=detail)

    def _emit(self, keyring: Keyring | None, seq: int, prev: str, stamp: str, event: str, *, operator: str | None = None, role: str | None = None, op: str | None = None, reason: str = "",
              params_sha256: str = "", dry_run_sha256: str = "", state_sha256: str = "", jti: str = "", resources: list | None = None, detail: str = "") -> dict:
        e = {"seq": seq, "at": stamp, "event": event, "operator": operator, "role": role, "op": op, "reason": str(reason)[:300], "params_sha256": params_sha256, "dry_run_sha256": dry_run_sha256,
             "state_sha256": state_sha256, "jti": jti, "resources": sorted(resources or [])[:20], "detail": str(detail)[:300], "prev": prev, "kid": keyring.active if keyring else None}
        digest = hashlib.sha256(canonical(e).encode("ascii")).hexdigest()
        e["hash"] = digest
        e["mac"] = keyring.mac(keyring.active, b"audit", digest.encode("ascii")) if keyring else None
        line = (canonical(e) + "\n").encode("ascii")
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        return e

    def entries(self, limit: int | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, "rb") as fh:
            rows = [json.loads(x) for x in fh if x.strip()]
        return rows[-limit:] if limit else rows

    def verify(self, keyring: Keyring | None = None, expected_head: str | None = None) -> dict:
        """Check the chain from the first entry: sequence numbers, links, hashes and (when the key of an entry is in ``keyring``) the HMACs. ``{'ok', 'entries', 'last_hash', 'problems'}``."""
        problems: list[str] = []
        prev, n, last, unverifiable = self.GENESIS, 0, self.GENESIS, 0
        try:
            rows = self.entries()
        except ValueError:
            return {"ok": False, "entries": 0, "last_hash": None, "unverifiable_macs": 0, "head_found": None, "problems": ["the log holds a line that is not JSON"]}
        any_signed = any(r.get("kid") is not None for r in rows)
        retired_at: dict[str, int] = {}                                 # kid -> position of the rotation record that retired it
        if keyring is not None:
            for j, r in enumerate(rows, 1):
                m = re.fullmatch(r"retired=([A-Za-z0-9_-]{1,32});active=([A-Za-z0-9_-]{1,32})", str(r.get("detail", "")))
                if r.get("event") == "key_rotation" and m and r.get("kid") == m.group(2) and keyring.get(m.group(2)) is not None and isinstance(r.get("mac"), str) \
                        and hmac.compare_digest(r["mac"].encode("ascii", "replace"), keyring.mac(m.group(2), b"audit", str(r.get("hash")).encode("ascii", "replace")).encode("ascii")):
                    retired_at.setdefault(m.group(1), j)
        for i, e in enumerate(rows, 1):
            n += 1
            try:
                body = {k: e[k] for k in self.FIELDS}
                digest = hashlib.sha256(canonical(body).encode("ascii")).hexdigest()
            except (KeyError, TypeError, ValueError):
                problems.append(f"entry {i} is malformed")
                break
            if e.get("seq") != i:
                problems.append(f"entry {i} has sequence number {e.get('seq')} (an entry was removed, added or reordered)")
            if e.get("prev") != prev:
                problems.append(f"entry {i} does not follow the previous entry's hash")
            if e.get("hash") != digest:
                problems.append(f"entry {i} was edited (its hash does not match its content)")
            kid = e.get("kid")
            if kid is None and (keyring is not None or any_signed):
                problems.append(f"entry {i} is unsigned (no key id) in a log that is, or must be, signed")
            if keyring is not None and kid is not None:
                if keyring.get(kid) is None:
                    if retired_at.get(kid, -1) > i:                    # a key that a rotation record (signed by a key in the keyring, later in the log) names as retired: its HMACs can no longer be checked, the chain still binds them
                        unverifiable += 1
                    else:
                        problems.append(f"entry {i} names the signing key {kid!r}, which is not in the keyring and was never recorded as retired by a signed rotation entry (a rewrite under an unknown key id looks like this)")
                elif not isinstance(e.get("mac"), str) or not hmac.compare_digest(e["mac"].encode("ascii", "replace"), keyring.mac(kid, b"audit", str(e.get("hash")).encode("ascii", "replace")).encode("ascii")):
                    problems.append(f"entry {i} has an invalid HMAC (forged or edited with another key)")
            prev = str(e.get("hash"))
            last = prev
        head_found = None
        if expected_head is not None:
            head_found = expected_head == self.GENESIS or any(r.get("hash") == expected_head for r in rows)
            if not head_found:
                problems.append("the recorded head hash is not in the log: entries were removed from the tail, or the log was rewritten, since it was recorded")
        return {"ok": not problems, "entries": n, "last_hash": last, "unverifiable_macs": unverifiable, "head_found": head_found, "problems": problems[:20]}


# ---------------------------------------------------------------------------------------------------------------------------------- locks
@contextlib.contextmanager
def resource_locks(directory: Path, resources: list[str]) -> Iterator[None]:
    """Hold an exclusive lock on every resource (sorted order, so no two callers deadlock), across threads (``flock`` on separate file descriptions) and across processes."""
    d = Path(directory) / "locks"
    private_dir(d)
    handles = []
    try:
        for r in sorted(set(resources)):
            fh = open_private(d / (hashlib.sha256(r.encode()).hexdigest()[:40] + ".lock"))
            handles.append(fh)
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield
    finally:
        for fh in reversed(handles):
            with contextlib.suppress(OSError):
                fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()


class Limiter:
    """Failure counter with exponential backoff, per key (a source address, an operator). After ``threshold`` failures within ``window`` seconds the key is locked for ``base * 2**(strikes-1)`` seconds (at
    most ``cap``); strikes decay after ``forget`` idle seconds or a success. In memory and per process (a restart or another process starts clean): a brake on guessing and on audit flooding, not a ledger."""

    def __init__(self, threshold: int, window: float = 600.0, base: float = 2.0, cap: float = 900.0, forget: float = 3600.0, max_keys: int = 5000):
        self.threshold, self.window, self.base, self.cap, self.forget, self.max_keys = threshold, window, base, cap, forget, max_keys
        self._s: dict = {}
        self._blocked = 0
        self._lock = __import__("threading").Lock()

    def check(self, key: object, now: float) -> None:
        with self._lock:
            st = self._s.get(key)
            if st and st["until"] > now:
                self._blocked += 1
                raise AuthzError(f"too many refused attempts: try again in {int(st['until'] - now) + 1} seconds", 429, "rate_limited")

    def fail(self, key: object, now: float) -> bool:
        """Count a failure; ``True`` exactly when this failure starts a lockout (the caller logs that one event, not the ones refused while locked)."""
        with self._lock:
            if len(self._s) >= self.max_keys and key not in self._s:
                oldest = min(self._s, key=lambda k: self._s[k]["last"])
                self._s.pop(oldest)
            st = self._s.setdefault(key, {"recent": [], "strikes": 0, "until": 0.0, "last": now})
            if now - st["last"] > self.forget:
                st["strikes"] = 0
            st["last"] = now
            st["recent"] = [t for t in st["recent"] if now - t < self.window] + [now]
            if len(st["recent"]) >= self.threshold:
                st["strikes"] += 1
                st["until"] = now + min(self.cap, self.base * 2 ** (st["strikes"] - 1))
                st["recent"] = []
                return True
            return False

    def ok(self, key: object) -> None:
        with self._lock:
            self._s.pop(key, None)

    def blocked_total(self) -> int:
        with self._lock:
            return self._blocked


def credential() -> str:
    """The ``Authorization`` header of the request on this thread (empty when called outside the HTTP layer)."""
    return reqctx.header("authorization")


def source() -> str:
    """The peer address of the request on this thread (a proxy's X-Forwarded-For is NOT trusted: it is client-supplied)."""
    return reqctx.header("remote") or "-"
