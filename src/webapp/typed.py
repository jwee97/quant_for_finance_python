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
    extra = set(body) - set(allowed)
    if extra:
        raise ApiError(f"{path} has no setting {sorted(extra)[0]!r}; it takes {sorted(allowed)}")


def num(body: dict, key: str, default, lo: float, hi: float, integer: bool = False, nullable: bool = False):
    """A strictly typed JSON number in ``[lo, hi]`` (see the module docstring); ``integer`` returns an ``int``, ``nullable`` allows an explicit null (returned as ``None``)."""
    raw = body.get(key, default)
    if raw is None:
        if nullable:
            return None
        raise ApiError(f"{key} must be a number, not null")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ApiError(f"{key} must be a number")
    v = float(raw)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ApiError(f"{key} must be between {lo:g} and {hi:g}")
    if integer and v != int(v):
        raise ApiError(f"{key} must be a whole number")
    return int(v) if integer else v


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
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or (positive and not float(x) > 0):
            raise ApiError(f"{key} must hold finite {'positive ' if positive else ''}numbers")
        out.append(float(x))
    return out
