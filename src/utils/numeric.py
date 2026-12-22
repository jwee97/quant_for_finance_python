"""Finite-number checks shared by every entry point that books a corporate action or a cash amount (foundation layer: imports only numpy).

One rule everywhere: a number is an int / float / numpy number that is finite; a bool, a string, bytes or ``None`` is never a number here (``float('2')`` and ``float(True)`` would silently succeed); and each kind of
quantity has an upper bound so ``1e300`` cannot zero a price history or turn an equity curve into ``inf``."""
from __future__ import annotations

import numpy as np

MAX_SPLIT_RATIO = 1e6                 # new shares per old share (the bound data.health, research.datalayer and research.integrity already used)
MAX_DIVIDEND_PER_SHARE = 1e6          # cash per share
MAX_CASH_AMOUNT = 1e15                # one deposit / withdrawal, in the account currency


def finite_number(x, name: str = "value", low: float | None = None, high: float | None = None, low_open: bool = False, error: type[Exception] = ValueError) -> float:
    """``float(x)`` of a finite real number inside the bounds (``low_open`` makes the lower bound exclusive); a bool, string, bytes, None or non-finite value is refused with ``error`` (a ValueError subclass)."""
    if x is None or isinstance(x, (bool, np.bool_, str, bytes)):
        raise error(f"{name} must be a number, got {x!r} (a flag or a string is not a number)")
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        raise error(f"{name} must be a number, got {x!r}") from None
    if not np.isfinite(v):
        raise error(f"{name} must be finite, got {x!r}")
    if low is not None and (v <= low if low_open else v < low):
        raise error(f"{name} must be {'greater than' if low_open else 'at least'} {low:g}, got {x!r}")
    if high is not None and v > high:
        raise error(f"{name} must be at most {high:g}, got {x!r}")
    return v
