"""List the OpenMP runtimes loaded into one interpreter after importing the given modules (default: the packages that ship their own).

Root-cause tool for the torch OpenMP failures seen only inside the full suite: torch, scikit-learn, xgboost (wheels vendor their own ``libgomp``) and
lightgbm (the system ``libgomp``) put several independent GNU OpenMP runtimes in one process. They are not fork-safe: a ``fork()`` after a runtime started
its thread pool leaves a child whose parallel regions wait forever for threads that do not exist. Measured here (torch 2.16, 4 cores): the child hangs with OMP_NUM_THREADS=4, and ALSO with OMP_NUM_THREADS=1 when MKL_NUM_THREADS=4 (tests/conftest.py sets OMP, MKL, OPENBLAS and NUMEXPR to 4 by default); it completes only when OMP, MKL and OPENBLAS are all 1. Pinning all three (the baseline runner's
``--pin-env`` sets them) avoids it, so does the ``spawn`` start method. ``KMP_DUPLICATE_LIB_OK`` concerns Intel's libiomp5 and is not a fix here.

    python scripts/openmp_runtimes.py [module ...]
"""
from __future__ import annotations

import importlib
import json
import re
import sys


def loaded_runtimes() -> list[str]:
    found = set()
    with open("/proc/self/maps") as fh:
        for line in fh:
            if re.search(r"(libgomp|libiomp|libomp)", line):
                found.add(line.split()[-1])
    return sorted(found)


def main(argv: list[str]) -> int:
    mods = argv or ["torch", "sklearn", "xgboost", "lightgbm"]
    failed = []
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as exc:                                                    # noqa: BLE001 - report, keep going
            failed.append(f"{m}: {type(exc).__name__}")
    print(json.dumps({"imported": [m for m in mods if not any(f.startswith(m + ":") for f in failed)], "import_failures": failed, "openmp_runtimes": loaded_runtimes()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
