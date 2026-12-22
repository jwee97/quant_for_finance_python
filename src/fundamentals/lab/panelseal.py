"""A receiver-verifiable seal on a factor panel handed from the Fundamentals Lab to the Alpha Lab (MASTER_SPEC 15.2: platform-sealed signals only).

The origin of an external signal panel ("historical" = built from a platform-sealed statement book, "simulated" = a seeded world, "typed" = numbers somebody wrote) used to be a label the SENDER wrote into the
request. A label proves nothing. Here the Fundamentals Lab signs, with the same HMAC key as its provenance tokens (:mod:`.book`), a payload that binds

* the ORIGIN the book's provenance proves (``historical`` only for a book sealed ``platform`` or ``platform_historical`` and unchanged since; ``simulated``; otherwise ``typed``),
* the digest of the statement book (the book id), the factor, the first and last date of the panel,
* the SHA-256 of the exact panel text, and the time of issue.

The Alpha Lab calls :func:`verify_panel_token` with the token and the panel text it received. A missing, malformed, edited, forged (other key), expired or replayed-on-another-panel token is refused with the
reason; a declared origin can never override the signed one. The token is an integrity control against careless or casual relabelling, not a security boundary: code in the same process can read the key
(see :func:`.book.sign_provenance`), and a process restart (without ``FUNDLAB_SIGNING_KEY``) invalidates every token issued before it.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone

from src.utils.timeparse import parse_formatted

from .book import _KEY

ORIGINS = ("historical", "simulated", "typed")
MAX_AGE = timedelta(days=14)
MAX_TOKEN_CHARS = 2000


class PanelTokenError(ValueError):
    """A panel token that cannot be accepted; the message is the reason shown to the user."""


def origin_of_source(source: str) -> str:
    """What a statement book of this provenance source proves about a panel built from it."""
    return {"platform": "historical", "platform_historical": "historical", "simulated": "simulated"}.get(source, "typed")


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def _sig(raw: bytes) -> str:
    return hmac.new(_KEY, b"panel-seal-v1|" + raw, hashlib.sha256).hexdigest()


def _same(a: str, b: str) -> bool:
    """Constant-time equality of two texts compared as UTF-8 bytes: ``hmac.compare_digest`` on ``str`` raises TypeError for a non-ASCII character, which would be an HTTP 500 instead of a refusal."""
    return hmac.compare_digest(a.encode("utf-8", "surrogatepass"), b.encode("utf-8", "surrogatepass"))


def panel_sha256(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def sign_panel(text: str, origin: str, book_digest: str, factor: str, first: str, last: str, now: datetime | None = None) -> str:
    """The token (text of hex digits and one dot, safe for a text field) for the exact panel ``text``."""
    if origin not in ORIGINS:
        raise PanelTokenError(f"origin must be one of {list(ORIGINS)}")
    payload = {"v": 1, "origin": origin, "book": str(book_digest)[:64], "factor": str(factor)[:60], "first": first, "last": last, "panel_sha256": panel_sha256(text),
               "issued_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    raw = _canonical(payload)
    return raw.hex() + "." + _sig(raw)


def verify_panel_token(token, text: str, now: datetime | None = None) -> dict:
    """The verified payload of ``token`` for the panel ``text``; raises :class:`PanelTokenError` (with the reason) for anything that is not exactly a token this process issued for this panel."""
    if not isinstance(token, str) or not token.strip():
        raise PanelTokenError("no panel token")
    token = token.strip()
    if len(token) > MAX_TOKEN_CHARS or token.count(".") != 1:
        raise PanelTokenError("the panel token is malformed")
    body, sig = token.split(".")
    try:
        raw = bytes.fromhex(body)
    except ValueError:
        raise PanelTokenError("the panel token is malformed") from None
    if not _same(sig, _sig(raw)):
        raise PanelTokenError("the panel token's signature is not valid for this platform (forged, edited, or issued by another process or key)")
    try:
        payload = json.loads(raw.decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        raise PanelTokenError("the panel token is malformed") from None
    if not isinstance(payload, dict) or payload.get("v") != 1 or payload.get("origin") not in ORIGINS:
        raise PanelTokenError("the panel token is malformed")
    if not _same(str(payload.get("panel_sha256", "")), panel_sha256(text)):
        raise PanelTokenError("the panel token was issued for another panel: the panel text does not match the one that was signed")
    try:
        issued = parse_formatted(str(payload["issued_at"]), "%Y-%m-%dT%H:%M:%SZ", "issued_at").to_pydatetime().replace(tzinfo=timezone.utc)
    except (KeyError, ValueError):
        raise PanelTokenError("the panel token is malformed") from None
    t = now or datetime.now(timezone.utc)
    if issued > t + timedelta(minutes=5):
        raise PanelTokenError("the panel token is dated in the future")
    if t - issued > MAX_AGE:
        raise PanelTokenError(f"the panel token expired (issued {payload['issued_at']}, valid {MAX_AGE.days} days): build the panel again in the Fundamentals Lab")
    return payload
