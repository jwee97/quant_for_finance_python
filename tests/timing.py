"""Clocks for tests that compare MEASURED time with a cost estimate or a documented latency bound.

The estimators of the app (``_est_*`` in the lab APIs, the 6 s inline / 240 s job routing) predict the seconds of COMPUTATION on an unloaded core. Measured with ``time.time()`` the same call on a machine
shared with other processes (load average 8 to 20 on 4 cores, as in this project's sessions) takes 2 to 6 times as long because the process waits for a core, and a strict bound then fails for a reason that has
nothing to do with the estimator. ``cpu_clock`` is the CPU time of THIS process (all its threads, so a request run as a background job in the app's own worker thread is counted too): it does not advance while
the process is waiting for a core, a socket or a sleep, so it measures the work. Use it for bounds on work (estimate versus measured, "refusals do no work"). Keep ``time.monotonic`` for the deadlines of wait
loops and for tests whose subject is a wall-clock behaviour (timeouts, retry back-off, a server that must answer while a client stalls).

With a multi-threaded BLAS the CPU time can exceed the wall time (several cores busy at once): that only makes a bound of the form "measured <= k * estimate" stricter, never looser.
"""

from __future__ import annotations

import time

cpu_clock = time.process_time


def load_factor(cap: float = 6.0) -> float:
    """How many times slower than an idle machine a CPU-bound job can be expected to run right now: the 1-minute load average divided by the number of cores, at least 1 and at most ``cap``. A DEADLINE for a job that is
    merely slow (not hung) is ``timeout * load_factor()``: a 600 s allowance is meant for a machine with a free core, and on one with a run queue of 5 per core the same work legitimately takes 5 times as long (the
    recorded ``recurrent_ppo`` job of ``tests/test_ml_model_params_api.py`` ran more than 900 s at load average 20 on 4 cores, and did not finish in a 600 s window). The cap keeps a real hang from waiting for ever.
    Re-evaluated on every poll, so a burst of load that ends lets the deadline fall back."""
    import os

    try:
        load = os.getloadavg()[0]
    except OSError:                                                                                              # pragma: no cover - platforms without a load average
        return 1.0
    return min(max(load / (os.cpu_count() or 1), 1.0), cap)
