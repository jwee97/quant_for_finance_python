"""Strictly typed readers for JSON request bodies, shared by the API modules.

Before this module each ``*_api.py`` carried its own copy of ``_only`` / ``_num`` / ``_bool`` / ``_choice`` (six, eight and four byte-identical copies respectively, found by
``scripts/audit_api_consistency.py``). The rules are the ones the independent verifications asked for and that the copies already implemented:

* a JSON number is an ``int`` or ``float`` that is not a ``bool`` (``True`` is not 1, a string is not a number), finite, inside its bounds; an integer setting must be a whole number;
* an explicit ``null`` is refused unless the setting is nullable;
* a boolean setting accepts only ``true`` / ``false`` (``bool("false")`` would be True);
* a choice is a string that is one of the options (an unhashable list or dict never reaches a set lookup);
* a body with a key the endpoint does not know is refused by name (a misspelt setting must not be silently ignored).

Everything raises :class:`ApiError`, which the server turns into HTTP 400. Nothing here coerces.
"""

from __future__ import annotations

import math

from .api import ApiError


def only(body, allowed, path: str) -> None:
    """The body is a JSON object and holds no key outside ``allowed``."""
    if not isinstance(body, dict):
        raise ApiError(f"{path} takes a JSON object")
    if "acknowledge_unvalidated" in body and not isinstance(body["acknowledge_unvalidated"], bool):
        raise ApiError(f"{path}: acknowledge_unvalidated must be true or false (an UNVALIDATED experiment is acknowledged only by the JSON boolean true)")
    extra = set(body) - set(allowed) - {"acknowledge_unvalidated"}                            # tolerated by every route; the status policy (webapp/status_policy.py) decides which act on it
    if extra:
        raise ApiError(f"{path} has no setting {sorted(extra)[0]!r}; it takes {sorted(allowed)}")


def num(body: dict, key: str, default, lo: float, hi: float, integer: bool = False, nullable: bool = False, label: str | None = None):
    """A strictly typed JSON number in ``[lo, hi]`` (see the module docstring); ``integer`` returns an ``int``, ``nullable`` allows an explicit null (returned as ``None``), ``label`` names the setting in messages.

    The type and the range are checked BEFORE any conversion to float: an integer literal of 400 digits is refused with the range message (not an OverflowError, which would be an HTTP 500), and an integer
    setting keeps an integer exactly (``2**62 + 1`` stays ``2**62 + 1``: it is never passed through a float)."""
    name = label or key
    raw = body.get(key, default)
    if raw is None:
        if nullable:
            return None
        raise ApiError(f"{name} must be a number, not null")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ApiError(f"{name} must be a number")
    if isinstance(raw, int):                                                                   # exact comparison with the bounds: Python compares an int with a float without converting the int
        if not lo <= raw <= hi:
            raise ApiError(f"{name} must be between {lo:g} and {hi:g}")
        if integer:
            return int(raw)
        try:
            return float(raw)
        except OverflowError:                                                                 # bounds of +-inf let a huge integer through the range test
            raise ApiError(f"{name} must be between {lo:g} and {hi:g}") from None
    if not math.isfinite(raw) or not lo <= raw <= hi:
        raise ApiError(f"{name} must be between {lo:g} and {hi:g}")
    if integer:
        if raw != int(raw):
            raise ApiError(f"{name} must be a whole number")
        return int(raw)
    return float(raw)


def whole(body: dict, key: str, default: int, lo: int, hi: int, label: str | None = None) -> int:
    """A strictly typed JSON INTEGER in ``[lo, hi]``: a JSON float (even 5.0), a boolean, null, a string or a list is refused, never coerced."""
    name = label or key
    raw = body.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ApiError(f"{name} must be a whole number written as a JSON integer (not a float, boolean, string or null)")
    if not lo <= raw <= hi:
        raise ApiError(f"{name} must be between {lo} and {hi}")
    return int(raw)


def num_optional(body: dict, key: str, default, lo: float, hi: float, integer: bool = False):
    """:func:`num` where an explicit null is allowed exactly when the default is ``None`` (the optional-setting convention of several labs)."""
    return num(body, key, default, lo, hi, integer=integer, nullable=default is None)


def boolean(body: dict, key: str, default: bool = False) -> bool:
    v = body.get(key, default)
    if isinstance(v, bool):
        return v
    raise ApiError(f"{key} must be true or false")


def boolean_text(body: dict, key: str, default: bool = False) -> bool:
    """Like :func:`boolean` but also accepts the strings 'true' and 'false' (any case), for the endpoints whose forms post a select's text; anything else is refused (``bool('false')`` is True)."""
    v = body.get(key, default)
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    raise ApiError(f"{key} must be true or false")


def choice(body: dict, key: str, options, default):
    v = body.get(key, default)
    if isinstance(v, bool) or not isinstance(v, str) or v not in options:
        raise ApiError(f"{key} must be one of {list(options)}")
    return v


def option(body: dict, key: str, options, default):
    """A value that is one of ``options`` of ANY hashable type (``1`` / ``-1`` for a side); a boolean is never accepted for a numeric option, and an unhashable value (list, dict) is refused, not looked up in a set."""
    v = body.get(key, default)
    try:
        ok = not isinstance(v, bool) and v in options
    except TypeError:
        ok = False
    if not ok:
        raise ApiError(f"{key} must be one of {list(options)}")
    return v


def text(body: dict, key: str, default: str | None = None, maxlen: int = 200) -> str | None:
    v = body.get(key, default)
    if v is None and default is None:
        return None
    if not isinstance(v, str) or not v or len(v) > maxlen:
        raise ApiError(f"{key} must be a non-empty string of at most {maxlen} characters")
    return v


def items(body: dict, key: str, cap: int, minimum: int = 1, default=None) -> list:
    """A list with ``minimum`` to ``cap`` entries (the cap is checked before anything is allocated from it)."""
    v = body.get(key, default)
    if not isinstance(v, list) or not minimum <= len(v) <= cap:
        raise ApiError(f"{key} must be a list of {minimum} to {cap} items")
    return v


def numbers(body: dict, key: str, lo_n: int, hi_n: int, positive: bool = False) -> list[float]:
    """A list of ``lo_n`` to ``hi_n`` finite numbers (no booleans, strings or nulls); ``positive`` requires every entry > 0."""
    v = items(body, key, hi_n, minimum=lo_n)
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ApiError(f"{key} must hold finite {'positive ' if positive else ''}numbers")
        try:
            f = float(x)
        except OverflowError:                                                                  # an integer literal beyond the float range (400 digits) is not a finite number
            raise ApiError(f"{key} must hold finite {'positive ' if positive else ''}numbers") from None
        if not math.isfinite(f) or (positive and not f > 0):
            raise ApiError(f"{key} must hold finite {'positive ' if positive else ''}numbers")
        out.append(f)
    return out
