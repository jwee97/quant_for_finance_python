"""Single-thread BLAS for small dense linear algebra on a machine whose cores are shared.

Why: the interior-point method of the portfolio engine, the Hawkes likelihood and similar kernels factorise or multiply dense matrices of a few hundred rows or fewer. With a multi-threaded BLAS (OpenBLAS
by default) on a machine whose cores are busy with other processes the BLAS threads spin waiting for each other: measured here (``scripts/benchmark_methods.py``) a constrained QP of 50 to 240 variables
took 0.3 to 9.7 s and a 2-asset Hawkes fit 0.6 to 1.5 s, against 0.01 to 0.09 s and 0.2 s with one BLAS thread. The systems are too small to gain from threads.

**What the OpenBLAS in this environment does** (measured, ``tests/test_verify_engineering_jobs.py`` and ``tests/test_benchmarks.py``): the thread count is PROCESS-wide (while a holder is inside the context
every thread's BLAS calls are single-threaded; that is the price), but a call to ``set_num_threads`` is only honoured when it comes from the thread that FIRST set it, for as long as that thread is alive; calls
from any other thread are silently ignored. A design in which whichever thread happens to be last out restores the original count therefore fails at random (a worker that is not the owner "restores" nothing and
BLAS stays at one thread for good: about once in 1 to 50 rounds of three overlapping holders). The same applies to the main thread once it has called ``set_num_threads`` for any reason.

**Design.** One process-wide, lock-protected reference count. The original thread counts of every BLAS library (NumPy and SciPy each bundle their own OpenBLAS) are captured once, when the count goes 0 -> 1, and
restored once, when it goes 1 -> 0; holders in between change nothing, so an overlapping holder leaving first cannot lift the limit of one still inside. Every ``set_num_threads`` is executed by ONE dedicated
daemon thread (the governor), which therefore becomes the owner, so it does not matter which request thread enters or leaves last. Each change is read back; if the governor's call was ignored (another thread
already owns the setting, e.g. code that called ``threadpoolctl`` from the main thread) the calling thread tries, and if that fails too the limit is simply not applied (a warning is logged once): the context never
makes a change it cannot undo. A restore that could not be applied is retried at the next entry. The context is applied around the small-system solvers only, never around a whole request handler.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import queue
import threading
from contextlib import nullcontext

_log = logging.getLogger(__name__)


class _Governor:
    """One daemon thread that performs every ``set_num_threads`` of this module (see the module docstring: the owner of OpenBLAS's setting must be a thread that outlives the holders)."""

    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()

    def _loop(self):
        while True:
            fn, done, box = self._queue.get()
            try:
                box["value"] = fn()
            except BaseException as error:                                                    # noqa: BLE001 - handed back to the caller
                box["error"] = error
            done.set()

    def call(self, fn, timeout: float = 30.0):
        if self._thread is not None and threading.current_thread() is self._thread:
            return fn()
        with self._start_lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="blas-governor", daemon=True)
                self._thread.start()
        done, box = threading.Event(), {}
        self._queue.put((fn, done, box))
        if not done.wait(timeout):
            raise TimeoutError("the BLAS governor did not answer")
        if "error" in box:
            raise box["error"]
        return box.get("value")


_GOVERNOR = _Governor()


def _set_and_verify(lib, n: int) -> bool:
    """Set ``lib`` to ``n`` threads and read it back: first through the governor, then, if that was ignored, from the calling thread."""
    if lib.num_threads == n:
        return True
    for how in ("governor", "caller"):
        with contextlib.suppress(Exception):                                                    # a failing library is reported by the read-back below
            if how == "governor":
                _GOVERNOR.call(lambda: lib.set_num_threads(n))
            else:
                lib.set_num_threads(n)
        if lib.num_threads == n:
            return True
    return False


class _SerialBlas:
    """Reference-counted single-thread BLAS context (see the module docstring for the design and for why every change goes through one thread)."""

    _lock = threading.Lock()
    _count = 0
    _original: list | None = None                                                            # [(library controller, thread count)] captured when the count went 0 -> 1
    _shared = None                                                                           # the same list while a holder is inside (None otherwise): kept for the tests of the earlier design
    _unrestored: list = []                                                                   # libraries a restore could not reach: retried at the next entry
    _warned = False

    @staticmethod
    def _libraries():
        try:
            from threadpoolctl import ThreadpoolController
        except ImportError:                                                           # pragma: no cover - threadpoolctl is a scikit-learn dependency
            return []
        return list(ThreadpoolController().select(user_api="blas").lib_controllers)

    @classmethod
    def _warn(cls, what: str) -> None:
        if not cls._warned:
            cls._warned = True
            _log.warning("blas_serial: %s (another thread owns OpenBLAS's thread setting); the single-thread limit is not applied", what)

    def __enter__(self):
        cls = _SerialBlas
        with cls._lock:
            if cls._count == 0:
                if cls._unrestored:                                                          # a restore that failed earlier: try again from here
                    cls._unrestored = [(lib, n) for lib, n in cls._unrestored if not _set_and_verify(lib, n)]
                libs = cls._libraries()
                cls._original = [(lib, lib.num_threads) for lib in libs]
                cls._shared = cls._original
                for lib, _ in cls._original:
                    if not _set_and_verify(lib, 1):
                        cls._warn("could not set a library to one thread")
            cls._count += 1
        return self

    def __exit__(self, *exc):
        cls = _SerialBlas
        with cls._lock:
            cls._count -= 1
            if cls._count == 0 and cls._original is not None:
                failed = [(lib, n) for lib, n in cls._original if not _set_and_verify(lib, n)]
                if failed:
                    cls._unrestored = failed
                    cls._warn("could not restore a library's thread count")
                cls._original = None
                cls._shared = None
        return False


def blas_serial(size: int = 10 ** 9, threshold: int = 0):
    """A context in which BLAS uses ONE thread (see :class:`_SerialBlas`) when ``size >= threshold`` (a no-op context otherwise: entering the thread-pool control costs milliseconds).

    Why: the interior-point method factorises dense systems of a few hundred unknowns; on a machine whose cores are shared with other processes a multi-threaded BLAS spins waiting for its siblings, and
    a 320 x 320 factorisation that takes 1.5 ms alone took 1.4 s (a 17 s solve instead of 0.2 s, measured with OPENBLAS_NUM_THREADS=4 on a shared 4-core machine). The systems here are too small to gain from threads."""
    return _SerialBlas() if size >= threshold else nullcontext()


def serial_blas(fn):
    """Decorator: run ``fn`` inside :func:`blas_serial`. The undecorated function is ``fn.__wrapped__`` (the benchmarks time both)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with blas_serial():
            return fn(*args, **kwargs)

    return wrapper
