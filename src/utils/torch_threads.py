"""Scoped torch thread count: library trainers that want one intra-op thread (tiny networks, no contention with the web server) used to call ``torch.set_num_threads(1)`` and never put the count back, so the PROCESS
stayed at one thread for every later caller (and the test-isolation guard saw the change). ``single_thread`` / ``restoring_threads`` set the count for the duration of a call and restore the previous value on exit,
also when the call raises."""
from __future__ import annotations

import functools
import importlib
from contextlib import contextmanager


@contextmanager
def single_thread(n: int = 1):
    """``with single_thread(): ...`` runs with ``torch`` at ``n`` intra-op threads and restores the previous count afterwards (a no-op when torch is not installed)."""
    try:
        torch = importlib.import_module("torch")                       # not a module-level torch import: this helper is not a neural entry point
    except ImportError:
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(int(n))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def restoring_threads(n: int = 1):
    """Decorator form of :func:`single_thread` for a function or method."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            with single_thread(n):
                return fn(*args, **kwargs)
        return inner
    return wrap
