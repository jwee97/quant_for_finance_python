"""Cooperative cancellation and progress for long numerical loops, without importing the web layer.

A background job (``App.submit_task``) can be cancelled and shows a progress message only when its work function calls the ``progress`` callback it is given. A Monte Carlo loop three layers
down (a simulation of 20,000 replications) has no access to that callback. :func:`checkpoint` is the bridge: library code calls ``checkpoint(done / total, "replication 4,000 of 20,000")`` at a
sensible interval; when a job is running on this thread the call forwards the fraction and the note to the job and raises :class:`Cancelled` (a ``BaseException``, so that a library ``except
Exception`` cannot swallow a stop) when the job was asked to stop; outside a job (a script, a test) it does nothing and costs one context-variable read.

Nothing is interrupted between checkpoints: a loop that never calls it can only be stopped when it ends (its result is then discarded).
"""

from __future__ import annotations

from src.utils.numeric import positive_int

import contextlib
import contextvars
import logging
import math
from collections.abc import Callable, Iterator

_hook: contextvars.ContextVar[Callable[[float | None, str | None], None] | None] = contextvars.ContextVar("cancellation_hook", default=None)


class Cancelled(BaseException):
    """Somebody asked the running job to stop. A ``BaseException`` on purpose (see the module docstring)."""


def clean_fraction(fraction) -> float | None:
    """A fraction in [0, 1], or ``None`` when ``fraction`` is not a finite real number (a string, a list, a boolean, NaN, infinity, an integer too large for a float): such a value is ignored, never raised, so a
    careless caller cannot break the job it is reporting on; the first one seen is logged. Values outside [0, 1] are clamped."""
    if fraction is None:
        return None
    try:
        if isinstance(fraction, bool):
            raise TypeError("a boolean is not a fraction")
        f = float(fraction) if isinstance(fraction, (int, float)) else float("nan")
    except (TypeError, ValueError, OverflowError):
        f = float("nan")
    if not math.isfinite(f):
        global _warned
        if not _warned:
            _warned = True
            logging.getLogger(__name__).warning("a progress fraction that is not a finite number was ignored: %.60r", fraction)
        return None
    return min(max(f, 0.0), 1.0)


_warned = False


def checkpoint(fraction: float | None = None, note: str | None = None) -> None:
    """Report ``fraction`` of the work done (0 to 1, or ``None`` when unknown) and optionally say what it is doing; raises :class:`Cancelled` if the running job was asked to stop. A no-op outside a job."""
    hook = _hook.get()
    if hook is None:
        return
    hook(clean_fraction(fraction), note)


@contextlib.contextmanager
def use(hook: Callable[[float | None, str | None], None]) -> Iterator[None]:
    """Install ``hook(fraction, note)`` for the code that runs inside the ``with`` on this thread / context (the job runner does this around the work function)."""
    token = _hook.set(hook)
    try:
        yield
    finally:
        _hook.reset(token)


def every(total: int, step: int | None = None) -> Callable[[int], None]:
    """A loop helper: ``tick = every(n_sims)``; call ``tick(i)`` once per iteration and it reaches :func:`checkpoint` about 100 times (or every ``step`` iterations) with ``i / total``."""
    total = max(int(total), 1)
    gap = max(positive_int(step, "step") if step is not None else total // 100, 1)

    def tick(i: int) -> None:
        if i % gap == 0:
            checkpoint(i / total)

    return tick
