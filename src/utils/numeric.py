"""Finite-number checks shared by every entry point that books a corporate action or a cash amount (foundation layer: imports only numpy).

One rule everywhere: a number is an int / float / numpy number that is finite; a bool, a string, bytes or ``None`` is never a number here (``float('2')`` and ``float(True)`` would silently succeed); and each kind of
quantity has an upper bound so ``1e300`` cannot zero a price history or turn an equity curve into ``inf``."""
from __future__ import annotations

import numpy as np
import pandas as pd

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


def finite_limit(x: object, name: str = "limit", allow_zero: bool = False, allow_none: bool = False, error: type[Exception] = ValueError) -> float | None:
    """A LIMIT (a maximum age, gap, staleness, tolerance or time-to-live) as a finite float that is positive (``allow_zero`` admits 0). ``a > nan`` is False for every value, so a NaN limit switches the check it
    guards OFF; an infinite one never fires; a negative one rejects everything or means nothing. ``allow_none`` passes None through ('no limit', stated explicitly). A flag, string or bytes is refused."""
    if x is None:
        if allow_none:
            return None
        raise error(f"{name} is required")
    v = finite_number(x, name, low=0.0, low_open=not allow_zero, error=error)
    return v


def positive_int(x: object, name: str = "count", low: int = 1, error: type[Exception] = ValueError) -> int:
    """A whole-number count (of bars, steps, periods) of at least ``low``: a flag, string, NaN, infinity or fraction is refused (``int(float('inf'))`` raises a raw OverflowError, ``int(nan)`` a raw ValueError without the name,
    and a step of zero would make a loop endless)."""
    v = finite_number(x, name, low=float(low), error=error)
    if v != int(v):
        raise error(f"{name} must be a whole number, got {x!r}")
    return int(v)


MAX_REPLICATIONS = 10_000_000          # the most simulation paths / bootstrap resamples / replications any study here can sensibly ask for: a larger count is a typo or an attempt to hang the process
MAX_COUNT = 1_000_000_000              # the most elements, lags, windows or horizons any in-memory computation here can hold: a larger count overflows a C integer or exhausts memory, never a real request
MAX_RESTARTS = 10_000                  # the most random restarts of an optimiser


def checked_counts(*, non_negative: tuple = (), positive: tuple = (), finite: tuple = (), whole: tuple = (), maximum: dict | None = None, probability: tuple = (), error: type[Exception] = ValueError):
    """A decorator that checks count-like arguments of a function (a lag, an embargo, a skip, a delay, a horizon in bars or days) when they are GIVEN, before the body runs.

    ``non_negative``: finite, not a flag, zero or more (a negative lag, embargo or skip reads the future); ``positive``: the same, above zero; ``finite``: finite and not a flag, sign unrestricted (a fixing lag
    before the payment is negative by convention); ``whole``: the named arguments must also be whole numbers. A violation is a ValueError that names the function and the argument. The stored or returned
    values are not changed. ``probability``: finite and strictly between 0 and 1 (a level, alpha, coverage or quantile: 1 or 0 divides by zero or reads past the sample, infinity overflows). ``maximum``: ``{name: limit}``, an argument above its documented limit is refused (a huge replication count would hang the process or overflow). ``error`` is the exception class raised (a module's own domain error that subclasses ValueError, so its callers keep catching it). Put it directly above ``def`` (above ``__init__`` for a class)."""
    import functools
    import inspect

    maximum = dict(maximum or {})
    names = tuple(dict.fromkeys(tuple(non_negative) + tuple(positive) + tuple(finite) + tuple(maximum) + tuple(probability)))

    def decorate(func):
        sig = inspect.signature(func)
        label = getattr(func, "__qualname__", getattr(func, "__name__", "function")).replace(".__init__", "")

        def _check(bound):
            for n in names:
                if n not in bound or bound[n] is None:
                    continue
                where = f"{label}({n})"
                low = 0.0 if n in non_negative else (0.0 if n in positive or n in probability else None)
                value = bound[n]
                if isinstance(value, (np.ndarray, list, tuple, pd.Series)):                       # one count per row (a horizon per label): every element is judged
                    for item in np.asarray(value).ravel().tolist():
                        v = finite_number(item, where, low=low, low_open=n in positive or n in probability)
                        if n in probability and v >= 1.0:
                            raise ValueError(f"{where} must be strictly between 0 and 1, got {item!r}")
                        if n in whole and v != int(v):
                            raise ValueError(f"{where} must hold whole numbers, got {item!r}")
                        if n in maximum and v > maximum[n]:
                            raise ValueError(f"{where} may not exceed {maximum[n]}, got {item!r}")
                    continue
                v = finite_number(value, where, low=low, low_open=n in positive or n in probability)
                if n in probability and v >= 1.0:
                    raise ValueError(f"{where} must be strictly between 0 and 1, got {value!r}")
                if n in whole and v != int(v):
                    raise ValueError(f"{where} must be a whole number, got {value!r}")
                if n in maximum and v > maximum[n]:
                    raise ValueError(f"{where} may not exceed {maximum[n]}, got {value!r}")

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = sig.bind_partial(*args, **kwargs).arguments
            try:
                _check(bound)
            except ValueError as exc:
                if error is ValueError:
                    raise
                raise error(str(exc)) from None
            return func(*args, **kwargs)

        wrapper.__count_check__ = _check                                   # the defaults sweep (tests/test_checked_counts_defaults.py) feeds every default through the same check
        wrapper.__count_names__ = tuple(names)
        return wrapper

    return decorate
