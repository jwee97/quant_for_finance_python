"""Validation of the time fields of record classes (dataclasses): the one mechanism that makes a record refuse a bad time when it is BUILT.

A passive record (a fill, a journal entry, a fold, a filing reference ...) used to store whatever it was handed: ``Fold(train_start='garbage')`` was a valid object and the error surfaced, if at all, far from the
cause. ``@time_fields(instants=("ts",), optional=("expiry",), durations=("age",), limits=("tolerance",))`` wraps ``__init__`` so that after the normal construction

* every field in ``instants`` is an explicit instant (through ``utils.timeparse.parse_time``: numbers, 'now', NaT, '' and interval text are refused),
* every field in ``optional`` is None or such an instant,
* every field in ``collections`` is a collection of explicit instants (no NaT),
* every field in ``durations`` is None (when listed in ``optional_durations``) or a duration (``parse_duration``),
* every field in ``limits`` is a finite non-negative number (``utils.numeric.finite_limit``; None allowed when listed in ``optional_limits``).

The stored value is NOT changed (backward compatibility: a record keeps the type it was given); only a bad value is refused, with a ValueError that names the class and the field. Put the decorator above ``@dataclass``."""
from __future__ import annotations

import functools

from .numeric import finite_limit
from .timeparse import as_datetime_index, parse_duration, parse_time


def time_fields(*, instants: tuple = (), optional: tuple = (), collections: tuple = (), durations: tuple = (), optional_durations: tuple = (), limits: tuple = (), optional_limits: tuple = ()):
    def decorate(cls):
        original = cls.__init__

        @functools.wraps(original)
        def __init__(self, *args, **kwargs):
            original(self, *args, **kwargs)
            who = cls.__name__
            for f in instants:
                parse_time(getattr(self, f), f"{who}.{f}")
            for f in optional:
                v = getattr(self, f)
                if v is not None:
                    parse_time(v, f"{who}.{f}")
            for f in collections:
                v = getattr(self, f)
                if v is not None:
                    as_datetime_index(v, what=f"{who}.{f}", required=True)
            for f in durations:
                parse_duration(getattr(self, f), f"{who}.{f}")
            for f in optional_durations:
                v = getattr(self, f)
                if v is not None:
                    parse_duration(v, f"{who}.{f}")
            for f in limits:
                finite_limit(getattr(self, f), f"{who}.{f}", allow_zero=True)
            for f in optional_limits:
                finite_limit(getattr(self, f), f"{who}.{f}", allow_zero=True, allow_none=True)

        cls.__init__ = __init__
        return cls

    return decorate
