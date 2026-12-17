"""Stress test of the single-thread BLAS context (src/utils/threads.py) in fresh processes: many overlapping worker-thread holders, random order of leaving, nesting, exceptions, the main thread as a holder,
asymmetric starting counts, every OMP setting. The design requirement (see the module docstring): the original thread counts come back, exactly, after every round, and a holder that is still inside keeps the
limit when an overlapping holder leaves first. ``scripts/stress_blas_context.py`` is the same test as a script (run it in a loop to look for rare failures)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(omp, flags, rounds=300, seed=1):
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    if omp:
        env["OMP_NUM_THREADS"] = omp
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "stress_blas_context.py"), str(rounds), str(seed), *flags], cwd=ROOT, capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-1000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("omp", ["", "1", "2", "4"])
@pytest.mark.parametrize("flags", [[], ["--main-first"], ["--asym"]])
def test_overlapping_holders_always_restore_the_exact_counts_and_keep_the_limit_while_inside(omp, flags):
    out = _run(omp, flags, seed=7)
    assert out["problems"] == [], out["problems"][:3]
    assert out["count_after"] == 0 and out["unrestored"] == 0


def test_a_different_seed_changes_the_schedule_not_the_outcome():
    for seed in (2, 3, 4):
        out = _run("1", [], rounds=200, seed=seed)
        assert out["problems"] == [] and out["count_after"] == 0


def test_a_limit_that_cannot_be_applied_is_not_applied_and_nothing_is_left_changed():
    """If another thread already owns the setting (here: a thread that is still alive and set it first), the governor's change is ignored; the context must then change nothing and restore nothing."""
    code = """
import threading, json, numpy as np, scipy.linalg
from threadpoolctl import ThreadpoolController
libs = list(ThreadpoolController().select(user_api="blas").lib_controllers)
go, ready = threading.Event(), threading.Event()
def owner():
    for l in libs: l.set_num_threads(2)
    ready.set(); go.wait(60)
t = threading.Thread(target=owner); t.start(); ready.wait()
st = lambda: [l.num_threads for l in libs]
before = st()
res = {}
def worker():
    from src.utils.threads import blas_serial, _SerialBlas
    with blas_serial():
        res["inside"] = st()
    res["after"] = st(); res["count"] = _SerialBlas._count; res["unrestored"] = len(_SerialBlas._unrestored)
w = threading.Thread(target=worker); w.start(); w.join()
go.set(); t.join()
print(json.dumps({"before": before, **res}))
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "4"})
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["after"] == out["before"] and out["count"] == 0 and out["unrestored"] == 0
