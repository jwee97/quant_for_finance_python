"""Stress test of ``src.utils.threads.blas_serial`` (run as a script in a FRESH process: the behaviour depends on which thread first touched OpenBLAS's thread setting).

``python scripts/stress_blas_context.py [rounds] [seed] [--main-first] [--asym]`` prints one JSON line ``{"rounds", "problems": [...], "count_after", "init", "unrestored"}``; ``problems`` is empty when

* after every round (overlapping holders in worker threads, random counts, random order of leaving, nesting, exceptions, the main thread as a holder in some rounds) every BLAS library is back at the thread count it had
  before the first round;
* while any holder is inside, every library reports one thread, also for a holder that is still inside after an overlapping holder has left;
* the reference count returns to 0 and nothing is left unrestored.

``--main-first`` makes the main thread enter the context once before anything else (the case that used to leave a worker's later changes ignored); ``--asym`` starts with the libraries at different counts.
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run(rounds: int = 500, seed: int = 1, main_first: bool = False, asym: bool = False) -> dict:
    import numpy as np  # noqa: F401  (load the BLAS libraries)
    import scipy.linalg  # noqa: F401
    from threadpoolctl import ThreadpoolController

    from src.utils import threads
    from src.utils.threads import _SerialBlas, blas_serial

    def state():
        return sorted((lib.filepath.split("/")[-1], lib.num_threads) for lib in ThreadpoolController().select(user_api="blas").lib_controllers)

    if main_first:
        with blas_serial():
            pass
    libs = list(ThreadpoolController().select(user_api="blas").lib_controllers)
    if asym and len(libs) >= 2:
        threads._GOVERNOR.call(lambda: libs[1].set_num_threads(2))
    init = state()
    problems: list = []
    rng = random.Random(seed)
    lock = threading.Lock()

    def bad(tag, got):
        with lock:
            if len(problems) < 8:
                problems.append((tag, got))

    def check_inside(tag):
        s = state()
        if any(n != 1 for _, n in s):
            bad(tag + ":inside", s)

    for rnd in range(rounds):
        k = rng.randint(1, 6)
        gates = [threading.Event() for _ in range(k)]
        entered = [threading.Event() for _ in range(k)]
        fail = [rng.random() < 0.15 for _ in range(k)]                                    # some holders leave through an exception
        nest = [rng.random() < 0.3 for _ in range(k)]

        def holder(i):
            try:
                with blas_serial():
                    if nest[i]:
                        with blas_serial():
                            pass
                    entered[i].set()
                    check_inside(f"r{rnd}h{i}-in")
                    gates[i].wait(20)
                    check_inside(f"r{rnd}h{i}-before-leaving")
                    if fail[i]:
                        raise RuntimeError("boom")
            except RuntimeError:
                pass

        ts = [threading.Thread(target=holder, args=(i,)) for i in range(k)]
        main_holds = rng.random() < 0.2
        order = list(range(k))
        rng.shuffle(order)
        ctx = blas_serial() if main_holds else None
        if ctx is not None:
            ctx.__enter__()
        for t in ts:
            t.start()
            if rng.random() < 0.5:
                time.sleep(rng.random() * 0.002)
        for e in entered:
            e.wait(20)
        for i in order:
            gates[i].set()
            if rng.random() < 0.5:
                time.sleep(rng.random() * 0.002)
            if main_holds:
                check_inside(f"r{rnd}main-while-others-leave")
        for t in ts:
            t.join(30)
        if ctx is not None:
            check_inside(f"r{rnd}main-last")
            ctx.__exit__(None, None, None)
        s = state()
        if s != init:
            bad(f"r{rnd}:after", s)
            break
    return {"rounds": rounds, "problems": problems, "count_after": _SerialBlas._count, "init": init, "unrestored": len(_SerialBlas._unrestored)}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    print(json.dumps(run(int(args[0]) if args else 500, int(args[1]) if len(args) > 1 else 1, "--main-first" in sys.argv, "--asym" in sys.argv)))
