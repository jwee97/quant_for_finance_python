"""Keyed and unkeyed seals (P25.06.02). An UNKEYED seal is a SHA-256 over canonical content: tamper EVIDENCE against accidental or naive edits only (anyone who can recompute it defeats it). A KEYED seal
is HMAC-SHA-256 with a key supplied by the ENVIRONMENT (``QUANT_SEAL_KEY``, at least 16 bytes) or by the caller: it needs the key to produce and to verify. The key is never hard-coded, never stored and
never part of the sealed text or of an error message. A seal presented as keyed is never verified as unkeyed (no downgrade)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from collections.abc import Mapping

ENV_KEY = "QUANT_SEAL_KEY"
MIN_KEY_BYTES = 16


class SealError(ValueError):
    """A key that is missing, too short, or a seal that does not verify."""


def load_key(environ: Mapping | None = None) -> bytes | None:
    """The environment's seal key, or ``None`` if unset. A key shorter than 16 bytes is an error (a weak key would give false assurance)."""
    raw = (os.environ if environ is None else environ).get(ENV_KEY)
    if raw is None or raw == "":
        return None
    key = raw.encode("utf-8")
    if len(key) < MIN_KEY_BYTES:
        raise SealError(f"{ENV_KEY} must be at least {MIN_KEY_BYTES} bytes")
    return key


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _check_key(key) -> bytes:
    if isinstance(key, str):
        key = key.encode("utf-8")
    if not isinstance(key, (bytes, bytearray)) or len(key) < MIN_KEY_BYTES:
        raise SealError(f"a seal key is at least {MIN_KEY_BYTES} bytes")
    return bytes(key)


def seal(obj, *, domain: str, key: bytes | str | None = None) -> dict:
    """``{"mode": "hmac-sha256" | "unkeyed-sha256", "digest": hex}`` over ``domain`` and the canonical JSON of ``obj``. ``key=None`` gives the unkeyed (tamper-evidence-only) seal."""
    body = b"seal/v1\n" + domain.encode("ascii") + b"\n" + _canon(obj)
    if key is None:
        return {"mode": "unkeyed-sha256", "digest": hashlib.sha256(body).hexdigest()}
    return {"mode": "hmac-sha256", "digest": hmac.new(_check_key(key), body, hashlib.sha256).hexdigest()}


def verify(obj, sealed: Mapping, *, domain: str, key: bytes | str | None = None) -> bool:
    """True when ``sealed`` matches ``obj``. A keyed seal needs the key (without one it is refused, never downgraded); constant-time comparison."""
    if not isinstance(sealed, Mapping) or sealed.get("mode") not in ("hmac-sha256", "unkeyed-sha256") or not isinstance(sealed.get("digest"), str):
        raise SealError("not a seal")
    if sealed["mode"] == "hmac-sha256" and key is None:
        raise SealError("a keyed seal cannot be verified without its key")
    if sealed["mode"] == "unkeyed-sha256" and key is not None:
        raise SealError("an unkeyed seal presented to a keyed verifier: refused (no downgrade)")
    return hmac.compare_digest(seal(obj, domain=domain, key=key)["digest"], sealed["digest"])
