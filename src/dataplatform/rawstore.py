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
import unicodedata
import stat
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib import parse

from ..utils.providers import read_secret, redact
from ..utils.timeparse import parse_time, refuse_naive_clock_time
from . import registry
from .temporal import RAWSTORE as _RAWSTORE_PROFILE
from .temporal import TemporalRecord, iso_ms, normalise_utc

SCHEMA = 1
SECRET_PARAMS = re.compile(r"(?i)(^|[_-])(api[_-]?key|key|token|secret|password|passwd|signature|sig|auth|authorization|access[_-]?token|bearer|credentials?|pwd|cookies?)($|[_-])")
# the ONE rule for "is this name a credential": camelCase and PascalCase are split into words first (clientSecret -> client_Secret, APIKey -> API_Key), then SECRET_PARAMS needs a word boundary on both sides
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# 'name=value' pairs in a query string, a form body or free text; ';' separates pairs as well as '&' (urllib's parse_qsl no longer splits on ';')
# the value may be quoted (a repr / exception text: client_secret='X'): a quoted value is taken WHOLE, quotes included
_PAIR = re.compile(r"(?P<k>[^&;=\s?#\"']+)(?P<eq>[ \t]*=[ \t]*)(?P<v>\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^&;#\s\"']*)")
# a header-style line "Name: value" (a request dump pasted into a value); the whole value is masked when the name is a credential or a cookie header
_HEADER_LINE = re.compile(r"(?im)^(?P<pre>[ \t]*(?P<k>[A-Za-z0-9_.\- ]{1,60}?)[ \t]*:[ \t]*)(?P<v>[^\r\n]+)$")
# a header written inside a command line: curl -H 'X-API-Key: X', wget --header="Cookie: a=b" (the line-anchored rule above cannot see it)
_CMD_HEADER = re.compile(r"""(?i)(?P<pre>(?:^|\s)(?:-H|--header)(?:[ \t]+|=)(?P<q>["']?)(?P<k>[A-Za-z0-9_\-]{1,60})[ \t]*:[ \t]*)(?P<v>[^"'\r\n]+)""")
_COOKIE_HEADERS = frozenset({"cookie", "set-cookie", "set cookie", "proxy-authorization"})
# multipart form field: name="api_key" on one line, the value after the blank line
_MULTIPART = re.compile(r'(?is)(?P<head>name\s*=\s*"(?P<k>[^"\r\n]+)"[^\r\n]*\r?\n(?:[A-Za-z\-]+:[^\r\n]*\r?\n)*\r?\n)(?P<v>[^\r\n]+)')
# user:password@host with no scheme
_USERINFO_NOSCHEME = re.compile(r"(?<![\w/@.:\-])[\w.\-]+:[^\s@/:\"'<>]+@(?=[\w\-]+\.|localhost)")
# "name": "value" pairs of JSON-looking text (also text that is not valid JSON, or too deep to parse)
_JSONPAIR = re.compile(r"(?P<q>[\"'])(?P<k>(?:(?!(?P=q)).)+)(?P=q)\s*:\s*(?P<v>\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^,}\]\s]+)")
_AUTH_VALUE = re.compile(r"(?i)(?<![A-Za-z0-9])(?P<scheme>bearer|basic)\s+(?=\S{8,})[^\s\"',;]+")
_URL_IN_TEXT = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>\\]+")
_BOT_SEGMENT = re.compile(r"(?i)bot\d+:[^/]+")
# a path segment that FOLLOWS one of these is a credential (/token/<X>, /key/<X>); '/bot<digits>:<X>' (Telegram style) is one. 'auth', 'sig' and 'authorization' are NOT markers (/auth/login is not a secret)
PATH_MARKERS = frozenset({"token", "access_token", "access-token", "apikey", "api_key", "api-key", "key", "secret", "bearer", "password", "passwd", "signature"})
MASK = "***"


# Cyrillic/Greek letters that look like Latin ones (checked after NFKC, which already folds fullwidth forms)
_CONFUSABLES = str.maketrans({"\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0445": "x", "\u0455": "s", "\u0456": "i", "\u0443": "y", "\u03bf": "o", "\u03b1": "a", "\u03c1": "p"})
_NON_WORD = re.compile(r"[\W_]+")
_LETTER_DIGIT = re.compile(r"(?<=[A-Za-z])(?=[0-9])")                     # password2 / token2 / apikey1: a trailing number is a separate word (as in api_key_2)
# Default_Ignorable_Code_Point (Unicode 15) outside category Cf; every Cf character is removed as well
_IGNORABLE_RANGES = ((0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0), (0xE0100, 0xE01EF), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF))


def strip_invisible(text: str) -> str:
    """The text without Default_Ignorable_Code_Point and format (Cf) characters (zero-width space/joiner, soft hyphen, word joiner, BOM, bidi controls, variation selectors, tag characters, fillers)."""
    if text.isascii():
        return text
    return "".join(c for c in text if unicodedata.category(c) != "Cf" and not any(a <= ord(c) <= b for a, b in _IGNORABLE_RANGES))


def normalise_name(name: object) -> str:
    """The ONE normal form of a parameter / header / JSON-key name before the credential rule: NFKC (fullwidth forms), look-alike letters folded, camelCase split, any run of non-alphanumeric characters (``.``, space, ``:``, ``/``,
    ``-``, ``_``, tabs, padding) becomes one ``_``, case-folded. ``' client.Secret '`` and ``clientSecret`` both become ``client_secret``."""
    text = strip_invisible(unicodedata.normalize("NFKC", strip_invisible(str(name)))).translate(_CONFUSABLES)
    return _NON_WORD.sub("_", _LETTER_DIGIT.sub("_", _CAMEL.sub("_", text))).strip("_").casefold()


def is_credential_name(name: object) -> bool:
    """True when ``name`` (a parameter, header or JSON key) names a credential: ``api_key``, ``X-Api-Key``, ``Authorization``, ``clientSecret``, ``client.secret``, ``authToken``, ``secretKey`` ... (not ``monkey``, ``tokens``, ``author``)."""
    text = strip_invisible(str(name))
    return bool(SECRET_PARAMS.search(text) or SECRET_PARAMS.search(normalise_name(text)))
TEMPORAL_FIELDS = ("event_time", "valid_time", "publication_time", "known_time", "available_at", "revision", "ingestion_time")
SHA = re.compile(r"[0-9a-f]{64}")
MAX_AUDIT_DEPTH = 2048                                            # iterative walk: the bound exists for the report, not for the interpreter (PATH_MAX stops a real tree earlier)
MAX_AUDIT_ENTRIES = 2_000_000
MAX_RECORD_BYTES = 4_000_000                                      # a fetch record is a few hundred bytes plus the params; anything larger is not one (audit reads at most this much)


def _migrate_v0(data: dict) -> dict:
    """Schema 0: a fetch record written before the ``schema`` field existed (it has no ``temporal`` either). The view carries schema 1 and ``temporal=None`` (missing stays missing); the stored file is never rewritten."""
    out = dict(data)
    out["schema"] = 1
    out.setdefault("temporal", None)
    return out


MIGRATIONS = {0: _migrate_v0}                       # schema -> a function returning the record at the NEXT schema; schema == SCHEMA needs none


def migrate_record(data: dict) -> dict:
    """The record at the CURRENT schema, read through the migration registry. A missing ``schema`` is version 0; a version that is not an integer, is above ``SCHEMA`` (a future writer) or has no migration
    path is refused by name (:class:`RawStoreSchemaError`): an unknown record is never returned as an ordinary one."""
    v = data.get("schema", 0)
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise RawStoreSchemaError(f"fetch record schema {v!r} is not a version number")
    if v > SCHEMA:
        raise RawStoreSchemaError(f"fetch record schema {v} is newer than this reader (supports up to {SCHEMA}): refused")
    while v < SCHEMA:
        if v not in MIGRATIONS:
            raise RawStoreSchemaError(f"fetch record schema {v} has no migration path to {SCHEMA}")
        nxt = MIGRATIONS[v](data)
        w = nxt.get("schema") if isinstance(nxt, dict) else None
        if isinstance(w, bool) or not isinstance(w, int) or w <= v:
            raise RawStoreSchemaError(f"the migration of fetch record schema {v} did not advance the version (got {w!r}): refused")
        data, v = nxt, w
    return data


def to_fetch_record(data: dict) -> "FetchRecord":
    """A :class:`FetchRecord` from a stored record dict after migration; an unknown or missing field is :class:`RawStoreSchemaError` (never a raw ``TypeError``)."""
    try:
        return FetchRecord(**migrate_record(data))
    except TypeError as exc:
        raise RawStoreSchemaError(f"the fetch record does not match the record layout: {exc}") from None


class RawStoreError(ValueError):
    """A request the store refuses (unknown provider, bad hash, overwrite attempt, secret in the metadata)."""


class RawStoreSchemaError(RawStoreError):
    """A fetch record of an unknown, future or unmigratable schema version."""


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
    def put(self, body: bytes, *, provider: str, dataset: str, endpoint: str, retrieved_at: object, params: dict | None = None, http_status: int = 200, content_type: str = "", secrets: tuple = (), temporal: dict | None = None, naive_clock: str = "refuse") -> FetchRecord:
        """Store ``body`` exactly as received and its fetch record. ``retrieved_at`` is required (the store never reads the wall clock). Returns the record; ``record.sha256`` is the content address."""
        if not isinstance(body, (bytes, bytearray)):
            raise RawStoreError("the body is bytes exactly as received (decode and parse AFTER storing)")
        body = bytes(body)
        if naive_clock not in ("refuse", "utc"):
            raise RawStoreError("naive_clock must be 'refuse' or 'utc'")
        if naive_clock == "refuse":
            refuse_naive_clock_time(retrieved_at, "retrieved_at", RawStoreError)             # the receipt stamp of a stored response: a zone-less clock time is not an instant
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
    def _mask_pairs(text: str, depth: int = 0) -> str:
        """Every ``name=value`` whose name is a credential (percent-decoded first) keeps its name and loses its value: query strings, form bodies, ``;``-separated pairs, INI lines with spaces around ``=``.
        A value of any other pair that is percent-encoded (up to 3 levels) is decoded, scrubbed like a text value, and, when that found a credential, written back in the SAME encoded form."""
        def one(m) -> str:
            if is_credential_name(parse.unquote_plus(parse.unquote_plus(m["k"]))):
                return f"{m['k']}{m['eq']}{MASK}"
            v = m["v"]
            if "%" in v and depth < 6:
                decoded, levels = v, 0
                while levels < 3 and "%" in decoded:
                    nxt = parse.unquote(decoded)
                    if nxt == decoded:
                        break
                    decoded, levels = nxt, levels + 1
                clean = RawStore._scrub_text(decoded, (), depth + 3) if levels else decoded
                if levels and clean != decoded:
                    for _ in range(levels):
                        clean = parse.quote(clean, safe="")
                    return f"{m['k']}{m['eq']}{clean}"
            return m.group(0)
        return _PAIR.sub(one, text)

    @staticmethod
    def _mask_path(path: str) -> str:
        parts = path.split("/")
        out, previous = [], ""
        for seg in parts:
            if _BOT_SEGMENT.fullmatch(seg):
                out.append("bot" + MASK)
            elif seg and previous in PATH_MARKERS:
                out.append(MASK)
            else:
                out.append(seg)
            previous = parse.unquote(seg).lower()
        return "/".join(out)

    @staticmethod
    def _url_has_secret(url: str) -> bool:
        """True when the URL carries a credential (userinfo, a credential query/fragment pair, a credential path segment). A URL without one is left byte-identical inside text values."""
        try:
            split = parse.urlsplit(url)
        except ValueError:
            return True
        return ("@" in split.netloc or RawStore._mask_pairs(split.query) != split.query or RawStore._mask_pairs(split.fragment) != split.fragment
                or RawStore._mask_path(split.path) != split.path)

    @staticmethod
    def _mask_cmd_header(m) -> str:
        """``curl -H 'X-API-Key: X'``: the value goes when the header name is a credential or a cookie header (a Bearer/Basic value is left to the scheme rule)."""
        name = normalise_name(m["k"]).replace("_", " ")
        if not (is_credential_name(m["k"]) or name in _COOKIE_HEADERS or name.replace(" ", "-") in _COOKIE_HEADERS) or _AUTH_VALUE.match(m["v"].strip()):
            return m.group(0)
        return m["pre"] + MASK

    @staticmethod
    def _mask_header_line(m) -> str:
        """``Authorization: X``, ``x-api-key: X``, ``Cookie: session=X``: the whole value goes when the name is a credential or a cookie header. A value that already starts with a Bearer/Basic scheme is left to the scheme rule."""
        name = normalise_name(m["k"]).replace("_", " ")
        if not (is_credential_name(m["k"]) or name in _COOKIE_HEADERS or name.replace(" ", "-") in _COOKIE_HEADERS):
            return m.group(0)
        if m["v"].strip() == MASK or _AUTH_VALUE.match(m["v"].strip()):
            return m.group(0)
        return m["pre"] + MASK

    @staticmethod
    def _clean_url(url: str, *, normalise: bool) -> str:
        """The URL without user:password@, without a fragment (an OAuth fragment can carry the token), with credential-named query values masked (``&`` and ``;`` separated) and a credential path segment masked
        (``/bot<id>:<token>/``, or the segment after ``/token/``, ``/key/``, ``/secret/`` ...). ``normalise`` re-encodes the query the way the first version of the store did (hash stability of endpoints)."""
        try:
            split = parse.urlsplit(url)
        except ValueError:
            return RawStore._mask_pairs(re.sub(r"//[^/@\s]*@", "//", url)).split("#", 1)[0]
        userinfo = split.netloc.rsplit("@", 1)
        netloc = userinfo[-1] if len(userinfo) == 2 else split.netloc                                          # credentials in the URL (user:pass@host) are dropped
        query = RawStore._mask_pairs(split.query)
        if normalise:
            query = parse.urlencode(parse.parse_qsl(query, keep_blank_values=True), safe="*")
        return parse.urlunsplit((split.scheme, netloc, RawStore._mask_path(split.path), query, ""))

    @staticmethod
    def _scrub_text(text: str, secrets, depth: int = 0) -> str:
        """Credentials inside a TEXT value: URLs (userinfo, credential query values, credential path segments), JSON text holding credential-named fields, ``name=value`` pairs, ``Bearer <x>`` / ``Basic <x>``.
        Text without any of these is returned unchanged (hash stability)."""
        if depth < 15 and not text.isascii():
            bare = strip_invisible(text)                                                               # a zero-width character inside a credential word must not hide it; text that stays clean is returned as it was
            if bare != text:
                hidden = RawStore._scrub_text(bare, secrets, depth + 1)
                if hidden != bare:
                    return hidden
        out = text
        if len(out) < 2_000_000:
            out = _URL_IN_TEXT.sub(lambda m: RawStore._clean_url(m.group(0), normalise=False) if RawStore._url_has_secret(m.group(0)) else m.group(0), out)
            stripped = out.strip()
            if depth < 15 and stripped[:1] in "{[\"" and stripped[-1:] in "}]\"":
                try:
                    parsed = json.loads(stripped)
                except (ValueError, RecursionError):
                    parsed = None
                if isinstance(parsed, (dict, list, str)):                                              # a JSON object/array, or a JSON string that itself holds JSON (double encoding)
                    clean = RawStore._redact_value(parsed, secrets, depth + 1)
                    if clean != parsed:
                        out = json.dumps(clean)
            out = _JSONPAIR.sub(lambda m: f"{m['q']}{m['k']}{m['q']}: {json.dumps(MASK)}" if is_credential_name(m["k"]) and m["v"].strip("\"'") != MASK else m.group(0), out)
            out = RawStore._mask_pairs(out, depth)
            out = _MULTIPART.sub(lambda m: m["head"] + (MASK if is_credential_name(m["k"]) else m["v"]), out)
            out = _HEADER_LINE.sub(RawStore._mask_header_line, out)
            out = _CMD_HEADER.sub(RawStore._mask_cmd_header, out)
            out = _USERINFO_NOSCHEME.sub(MASK + "@", out)
            out = _AUTH_VALUE.sub(lambda m: f"{m['scheme']} {MASK}", out)
        return out

    @staticmethod
    def _redact_request(endpoint: str, params: dict, secrets) -> tuple[str, dict]:
        """The endpoint (query string included) and parameters with every secret value and every credential-named parameter replaced by ``***``."""
        if not isinstance(params, dict):
            raise RawStoreError("params is a mapping")
        ep = redact(RawStore._clean_url(str(endpoint), normalise=True), *secrets)
        return ep, RawStore._redact_params(params, secrets)

    @staticmethod
    def _redact_value(v, secrets, depth: int = 0):
        """One parameter value. Credential-named keys at ANY depth (dicts, lists, tuples) are masked; a 2-item ``[name, value]`` pair (a header list) whose name is a credential has its value masked; other scalars keep
        the historical encoding (numbers/None as they are, anything else ``redact(str(v))`` after the text scrub), so hashes of non-secret params are unchanged."""
        if depth > 20:
            raise RawStoreError("params are nested too deeply")
        if isinstance(v, dict):
            return RawStore._redact_params(v, secrets, depth + 1)
        if isinstance(v, (list, tuple)):
            if len(v) == 2 and isinstance(v[0], str) and is_credential_name(v[0]):
                return [RawStore._redact_value(v[0], secrets, depth + 1), MASK]
            return [RawStore._redact_value(x, secrets, depth + 1) for x in v]
        if isinstance(v, (int, float, bool)) or v is None:
            return v
        return redact(RawStore._scrub_text(str(v), secrets, depth), *secrets)

    @staticmethod
    def _redact_params(params: dict, secrets, depth: int = 0) -> dict:
        """Parameters with credentials masked (see :meth:`_redact_value`). Keys are text: a key that is not a string is written ``str(key)``, and when two keys would then be the same text (``1`` and ``'1'``) the
        non-string ones are written ``<type>:<text>`` (``int:1``), so no value is silently lost and the result does not depend on the order of the keys."""
        if depth > 20:
            raise RawStoreError("params are nested too deeply")
        texts = [str(k) for k in params]
        string_keys = {k for k in params if isinstance(k, str)}
        counts: dict = {}
        for t in texts:
            counts[t] = counts.get(t, 0) + 1
        out: dict = {}
        for k, v in params.items():
            text = str(k)
            if not isinstance(k, str) and counts[text] > 1:
                text = f"{type(k).__name__}:{text}"
                n = 1
                while text in out or text in string_keys:
                    n += 1
                    text = f"{type(k).__name__}#{n}:{str(k)}"
            name = redact(text, *secrets)
            out[name] = MASK if is_credential_name(text) else RawStore._redact_value(v, secrets, depth)
        return out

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
        return to_fetch_record(data)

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
        """The integrity audit: every object hashes to its name, every fetch record matches its own hash and points at an existing object whose size agrees, nothing else is in the store. Read-only; NEVER raises.

        Files are inspected with ``lstat`` and opened with ``O_NOFOLLOW | O_NONBLOCK``; only regular files are read (a symlink, FIFO, socket or device under the store is a finding, never opened), a fetch record is read
        up to ``MAX_RECORD_BYTES`` only, and an object is hashed in chunks. Whatever cannot be read (permissions, a vanished file, a record too deep for the JSON parser) becomes a finding of its own kind."""
        problems: list[dict] = []
        counts = {"objects": 0, "fetches": 0}
        referenced: set = set()
        object_names: set = set()

        def bad(kind: str, path, detail: str) -> None:
            try:
                shown = str(Path(path).relative_to(self.root))
            except ValueError:
                shown = str(path)
            problems.append({"kind": kind, "path": shown, "detail": detail})

        def regular(path: Path, kind: str):
            """The open file descriptor of a regular file, or None after reporting why not."""
            try:
                before = os.lstat(path)
            except OSError as error:
                bad("unreadable", path, f"{type(error).__name__}: {error.strerror or error}")
                return None
            if not stat.S_ISREG(before.st_mode):
                bad("not_regular_file", path, f"a {self._kind(before.st_mode)} where a regular file is required (never opened)")
                return None
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError as error:
                bad("unreadable", path, f"{type(error).__name__}: {error.strerror or error}")
                return None
            if not stat.S_ISREG(os.fstat(fd).st_mode):                                            # replaced between lstat and open
                os.close(fd)
                bad("not_regular_file", path, "changed type while being read (never opened)")
                return None
            return fd

        def entries(directory: Path):
            try:
                with os.scandir(directory) as it:
                    found = sorted(it, key=lambda e: e.name)
            except OSError as error:
                bad("unreadable", directory, f"{type(error).__name__}: {error.strerror or error}")
                return []
            return found

        def walk(top: Path):
            """Every non-directory under ``top``, in sorted depth-first order, with an explicit stack (never recursion): a tree deeper than MAX_AUDIT_DEPTH or larger than MAX_AUDIT_ENTRIES is a finding, not an error."""
            stack = [(top, 0)]
            seen = 0
            while stack:
                directory, depth = stack.pop()
                if depth > MAX_AUDIT_DEPTH:
                    bad("too_deep", directory, f"nested more than {MAX_AUDIT_DEPTH} directories deep: a store is three levels deep (not descended further)")
                    continue
                subdirs = []
                for entry in entries(directory):
                    seen += 1
                    if seen > MAX_AUDIT_ENTRIES:
                        bad("too_many_entries", directory, f"more than {MAX_AUDIT_ENTRIES} entries: the audit stops here")
                        return
                    path = Path(entry.path)
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        is_dir = False
                    if is_dir:
                        subdirs.append(path)
                    else:
                        yield path
                for sub in reversed(subdirs):
                    stack.append((sub, depth + 1))

        def check_object(path: Path) -> None:
            fd = regular(path, "object")
            if fd is None:
                return
            h = hashlib.sha256()
            try:
                with os.fdopen(fd, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
            except OSError as error:
                bad("unreadable", path, f"{type(error).__name__}: {error.strerror or error}")
                return
            if h.hexdigest() != path.name:
                bad("object_corrupt", path, "the bytes no longer hash to the object's name")

        def check_record(path: Path) -> None:
            fd = regular(path, "record")
            if fd is None:
                return
            try:
                with os.fdopen(fd, "rb") as fh:
                    raw = fh.read(MAX_RECORD_BYTES + 1)
            except OSError as error:
                bad("record_unreadable", path, f"{type(error).__name__}: {error.strerror or error}")
                return
            if len(raw) > MAX_RECORD_BYTES:
                bad("record_unreadable", path, f"longer than {MAX_RECORD_BYTES} bytes: not a fetch record")
                return
            try:
                data = json.loads(raw.decode("utf-8"))
            except RecursionError:
                bad("record_unreadable", path, "nested too deeply to be a fetch record")
                return
            except ValueError as error:                                                              # includes UnicodeDecodeError and JSONDecodeError
                bad("record_unreadable", path, str(error)[:200])
                return
            if not isinstance(data, dict):
                bad("record_malformed", path, f"valid JSON but a {type(data).__name__}, not a fetch record (an object)")
                return
            try:
                self._verify_record(data, path.stem)
                to_fetch_record(data)
            except RawStoreCorruption as error:
                bad("record_corrupt", path, str(error))
                return
            except RawStoreSchemaError as error:
                bad("record_schema", path, str(error))
                return
            except (RecursionError, ValueError, TypeError, OverflowError) as error:
                bad("record_unreadable", path, f"{type(error).__name__}: {str(error)[:160]}")
                return
            if not isinstance(data.get("sha256"), str) or not SHA.fullmatch(data["sha256"]) or isinstance(data.get("size"), bool) or not isinstance(data.get("size"), int):
                bad("record_malformed", path, "valid JSON but not a fetch record (an object with a hex sha256 and an integer size)")
                return
            referenced.add(data["sha256"])
            obj = self._obj(data["sha256"])
            try:
                st = os.lstat(obj)
            except OSError:
                bad("object_missing", path, f"points at object {data['sha256']}, which is not stored")
            else:
                if not stat.S_ISREG(st.st_mode):
                    bad("object_missing", path, f"points at object {data['sha256']}, which is not a regular file")
                elif st.st_size != data["size"]:
                    bad("size_mismatch", path, f"records {data['size']} bytes, the object has {st.st_size}")
            provider, dataset = data.get("provider"), data.get("dataset")
            if not isinstance(provider, str) or not isinstance(dataset, str) or f"{provider}/{dataset}" not in {r.key for r in registry.ROWS}:
                bad("unknown_provider", path, f"{str(provider)[:60]}/{str(dataset)[:60]} is not a registry row")

        try:
            root_stat = os.stat(self.root)
        except FileNotFoundError:
            root_stat = None                                                                        # no store yet: nothing to find
        except OSError as error:
            bad("store_unreadable", self.root, f"{type(error).__name__}: {error.strerror or error}")
            root_stat = None
        if root_stat is not None and stat.S_ISDIR(root_stat.st_mode):
            for p in walk(self.root):
                try:
                    rel = p.relative_to(self.root).parts
                    if p.name.startswith(".tmp-"):
                        bad("temporary_file", p, "a left-over temporary file (an interrupted write)")
                    elif rel[0] == "objects" and len(rel) == 3 and SHA.fullmatch(p.name) and rel[1] == p.name[:2]:
                        counts["objects"] += 1
                        object_names.add(p.name)
                        check_object(p)
                    elif rel[0] == "fetches" and len(rel) == 2 and p.suffix == ".json" and SHA.fullmatch(p.stem):
                        counts["fetches"] += 1
                        check_record(p)
                    else:
                        bad("stray_file", p, "not an object, a fetch record or a temporary file of this store")
                except Exception as error:                                                           # the audit reports, it does not raise: whatever a hostile tree does is a finding
                    bad("audit_error", p, f"{type(error).__name__}: {str(error)[:160]}")
            for sha in sorted(object_names - referenced):
                problems.append({"kind": "orphan_object", "path": f"objects/{sha[:2]}/{sha}", "detail": "no fetch record refers to this object (not an error by itself: a put writes the object first)"})
        elif root_stat is not None:
            bad("store_unreadable", self.root, "the store root is not a directory")
        errors = [p for p in problems if p["kind"] != "orphan_object"]
        return {"root": str(self.root), "objects": counts["objects"], "fetch_records": counts["fetches"], "problems": problems, "ok": not errors, "errors": len(errors)}

    @staticmethod
    def _kind(mode: int) -> str:
        for test, name in ((stat.S_ISLNK, "symbolic link"), (stat.S_ISFIFO, "FIFO (named pipe)"), (stat.S_ISSOCK, "socket"), (stat.S_ISBLK, "block device"), (stat.S_ISCHR, "character device"), (stat.S_ISDIR, "directory")):
            if test(mode):
                return name
        return "special file"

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
