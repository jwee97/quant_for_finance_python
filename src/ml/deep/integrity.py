"""Authentication of checkpoint files.

A checkpoint is a pickle-based file. Loading one with ``torch.load(weights_only=False)`` runs whatever code the file contains, so a file must never reach that call unless this installation wrote it. A SHA-256 stored in a
file next to the checkpoint proves nothing about who wrote it (whoever can replace the checkpoint can replace its sidecar), so the unrestricted load is gated by an HMAC under a secret that stays on this machine:

* the secret is ``QUANT_LAB_INTEGRITY_KEY`` (hex) if set, else 32 random bytes kept in ``data/user/.integrity_key`` (created on first use, owner-only permissions where the system has them);
* every checkpoint written here gets a ``<name>.hmac`` sidecar, the HMAC-SHA256 of the file's bytes;
* a checkpoint is read with ``weights_only=True`` first (tensors, numbers, strings, lists and dicts only, which is all a checkpoint of this platform holds); the unrestricted load is used only when that fails AND the HMAC
  verifies. A file that needs the unrestricted load and has no valid HMAC (copied in from elsewhere, written by an older version, or planted) is refused and reported, never executed.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

ENV = "QUANT_LAB_INTEGRITY_KEY"
_cache: dict[str, bytes] = {}


def key_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "user" / ".integrity_key"


MIN_KEY_BYTES = 32                                                                                    # a hex key must decode to at least 32 bytes; any other text must be at least MIN_KEY_CHARS long
MIN_KEY_CHARS = 32                                                                                    # kept for readers of the module: a text key is its UTF-8 bytes, so it needs 32 characters
MIN_DISTINCT_BYTES = 4


def _parse(raw: str) -> tuple[bytes, bool]:
    """``(key bytes, acceptable)``: a hex string decoding to >= 32 bytes, or any other text of >= 32 characters (its UTF-8 bytes), with at least 4 distinct byte values (an empty, whitespace, short or trivially repeated key is NOT acceptable: anyone can compute a seal under it)."""
    raw = (raw or "").strip()
    try:
        k = bytes.fromhex(raw)
    except ValueError:
        k = raw.encode()
    return k, len(k) >= MIN_KEY_BYTES and len(set(k)) >= MIN_DISTINCT_BYTES                         # >= 32 bytes AND not a trivial repetition ('00' * 32, 'aa' * 32)


def _fallback(p) -> bytes:
    _volatile.add(str(p))                                                                               # guessable: usable for local checkpoint tags only, never for a status seal (see sign_durable)
    return hashlib.sha256((str(p) + str(os.getpid())).encode()).digest()


def key() -> bytes:
    env = os.environ.get(ENV)
    if env is not None and env != "":
        k, ok = _parse(env)
        return k if ok else _fallback("env:" + ENV)                                                       # a blank / short operator key is refused (checkpoints fall back to the volatile key)
    p = key_path()
    k = _cache.get(str(p))
    if k:
        return k
    try:
        if p.is_file():
            k, ok = _parse(p.read_text())
            if not ok:
                k = _fallback(p)                                                                          # an empty / truncated / short key file is not a key
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            k = secrets.token_bytes(32)
            tmp = p.with_name(p.name + f".{os.getpid()}")
            tmp.write_text(k.hex())
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            try:
                os.replace(tmp, p)                                                                           # two processes starting together: the first key wins, the other reads it
            except OSError:
                tmp.unlink(missing_ok=True)
            k, ok = _parse(p.read_text())
            if not ok:
                k = _fallback(p)
    except (OSError, ValueError):
        k = _fallback(p)                                                                                  # an unwritable disk: a key valid for this process only (nothing written earlier verifies)
    _cache[str(p)] = k
    return k


_volatile: set = set()


class KeyUnavailable(RuntimeError):
    """No durable (persisted or operator-supplied) integrity key exists: a seal cannot be made or checked."""


def durable_key() -> bytes:
    """The key, or ``KeyUnavailable`` when only the guessable per-process fallback exists (an unwritable disk). Status seals use this: no key means no seal, which the readers treat as unvalidated."""
    k = key()
    env = os.environ.get(ENV)
    if env is not None and env != "":
        if not _parse(env)[1]:
            raise KeyUnavailable("QUANT_LAB_INTEGRITY_KEY is blank or too short (a durable key is >= 32 bytes: 64 hex digits, or a text of >= 32 characters, not a trivial repetition): a status seal cannot be made or verified")
        return k
    if str(key_path()) in _volatile:
        raise KeyUnavailable("no durable integrity key (the key file cannot be written, is empty or too short, and QUANT_LAB_INTEGRITY_KEY is not set): a status seal cannot be made or verified")
    return k


def sign_durable(data: bytes) -> str:
    return hmac.new(durable_key(), data, hashlib.sha256).hexdigest()


def sign(data: bytes) -> str:
    return hmac.new(key(), data, hashlib.sha256).hexdigest()


def verify(data: bytes, signature: str) -> bool:
    return bool(signature) and hmac.compare_digest(sign(data), signature.strip())
