"""Single-thread BLAS for small dense linear algebra on a machine whose cores are shared.

Why: the interior-point method of the portfolio engine, the Hawkes likelihood and similar kernels factorise or multiply dense matrices of a few hundred rows or fewer. With a multi-threaded BLAS (OpenBLAS
by default) on a machine whose cores are busy with other processes the BLAS threads spin waiting for each other: measured here (``scripts/benchmark_methods.py``, load average 12 to 14 on 4 cores) a
constrained QP of 50 to 240 variables took 1.6 to 3.6 s and a 2-asset Hawkes fit 1.5 s, against 0.05 to 0.11 s and 0.28 s with one BLAS thread. The systems are too small to gain from threads.

The limit is PROCESS-wide (``threadpoolctl`` changes the BLAS library's setting, there is no per-thread setting in OpenBLAS), so while a holder is inside the context every thread's BLAS calls are
single-threaded. That is the price: a concurrent request that multiplies two 2,000 x 2,000 matrices runs on one core meanwhile. The context is therefore applied around the small-system solvers only,
never around a whole request handler, and is reference counted so that overlapping holders cannot restore the wrong value.
"""

from __future__ import annotations

import functools
import threading
from contextlib import nullcontext

class _SerialBlas:
    """Reference-counted single-thread BLAS context.

    The limit is set and restored LIBRARY BY LIBRARY with explicit thread counts (``ThreadpoolController``). An earlier version restored through ``threadpool_limits(...).restore_original_limits()``,
    which hands one number to every library of the same kind; NumPy and SciPy each bundle their own OpenBLAS, so with ``OMP_NUM_THREADS=1`` (one library at 1, the other at 4) overlapping holders
    left both at 1 for good about one run in six (found by ``tests/test_benchmarks.py``). Now the first holder records each library's true count, every holder records the counts it found and puts
    them back when it leaves (right for a BLAS whose setting is per calling thread), and the LAST holder out puts the first holder's counts back (right for a process-wide setting)."""

    _lock = threading.Lock()
    _count = 0
    _original: list | None = None
    _local = threading.local()

    @staticmethod
    def _libraries():
        try:
            from threadpoolctl import ThreadpoolController
        except ImportError:                                                           # pragma: no cover - threadpoolctl is a scikit-learn dependency
            return []
        return list(ThreadpoolController().select(user_api="blas").lib_controllers)

    def __enter__(self):
        with self._lock:
            libs = self._libraries()
            found = [(lib, lib.num_threads) for lib in libs]
            if _SerialBlas._count == 0:
                _SerialBlas._original = found
            _SerialBlas._count += 1
            for lib, _ in found:
                lib.set_num_threads(1)
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        stack.append(found)
        return self

    def __exit__(self, *exc):
        found = self._local.stack.pop()
        with self._lock:
            _SerialBlas._count -= 1
            for lib, n in found:
                lib.set_num_threads(n)
            if _SerialBlas._count == 0 and _SerialBlas._original is not None:
                for lib, n in _SerialBlas._original:
                    lib.set_num_threads(n)
                _SerialBlas._original = None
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
