"""Deterministic Monte Carlo harness for size / power / coverage studies (PHASE II P28.8.03), modelled on ``validation.sequential_sim`` and reusing its ``wilson`` interval.

Determinism by construction: replication ``r`` draws from ``numpy.random.default_rng(SeedSequence(seed).spawn(n_reps)[r])``, a stream that depends only on ``(seed, n_reps, r)``, never on the number of workers
or the batching. Results are collected in replication order, so ``n_jobs=1`` and ``n_jobs=k`` (joblib, process-based) return identical numbers (tested). A ``task`` is a module-level callable
``task(rng, **params) -> dict`` whose values are booleans (rates: Wilson interval + Monte Carlo SE ``sqrt(p(1-p)/R)``), numbers (mean + SE of the mean) or None (counted as missing, reported).

Every report is labelled ``simulation recovery under assumed generator``: it says how a procedure behaves when the data were drawn from the stated generator, nothing about real markets.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from ..utils.numeric import checked_counts
from .dm_tests import explicit_seed
from .sequential_sim import wilson

LABEL = "simulation recovery under assumed generator (synthetic; not empirical evidence)"
MAX_REPS = 200_000
MAX_JOBS = 8


def _one_batch(task: Callable, params: dict, seeds: list, first: int) -> list:
    return [(first + i, task(np.random.default_rng(s), **params)) for i, s in enumerate(seeds)]


def summarise(rows: list[dict], z: float = 1.96) -> dict:
    """Per output key: rate / mean with its Monte Carlo standard error (and Wilson interval for booleans)."""
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        vals = [r.get(k) for r in rows]
        present = [v for v in vals if v is not None]
        miss = len(vals) - len(present)
        if present and all(isinstance(v, (bool, np.bool_)) for v in present):
            kk, n = int(sum(bool(v) for v in present)), len(present)
            p, lo, hi = wilson(kk, n, z)
            out[k] = {"kind": "rate", "rate": p, "mc_se": math.sqrt(p * (1 - p) / n) if n else float("nan"), "wilson95": [lo, hi], "k": kk, "n": n, "missing": miss}
        elif present:
            a = np.asarray(present, dtype=float)
            a = a[np.isfinite(a)]
            out[k] = {"kind": "mean", "mean": float(a.mean()) if len(a) else float("nan"), "mc_se": float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else float("nan"), "n": int(len(a)), "missing": miss + len(present) - len(a)}
    return out


@checked_counts(positive=("n_reps",), whole=("n_reps", "seed"), non_negative=("seed",), error=ValueError)
@explicit_seed(ValueError)
def run_study(name: str, task: Callable, n_reps: int, seed: int = 0, n_jobs: int = 1, params: dict | None = None) -> dict:
    """Run ``task`` ``n_reps`` times with per-replication seeds; see the module docstring. ``n_jobs`` > 1 uses joblib's process pool (``task`` must be importable)."""
    if n_reps > MAX_REPS:
        raise ValueError(f"n_reps is capped at {MAX_REPS}")
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or not 1 <= n_jobs <= MAX_JOBS:
        raise ValueError(f"n_jobs must be a whole number between 1 and {MAX_JOBS}")
    params = dict(params or {})
    seeds = np.random.SeedSequence(seed).spawn(n_reps)
    t0 = time.perf_counter()
    if n_jobs == 1:
        done = _one_batch(task, params, seeds, 0)
    else:
        from joblib import Parallel, delayed

        size = max(1, -(-n_reps // (n_jobs * 4)))
        batches = [(i, seeds[i:i + size]) for i in range(0, n_reps, size)]
        parts = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_one_batch)(task, params, list(s), i) for i, s in batches)
        done = [x for part in parts for x in part]
    done.sort(key=lambda t: t[0])
    rows = [r for _, r in done]
    return {"study": name, "label": LABEL, "n_reps": n_reps, "seed": seed, "n_jobs": n_jobs, "params": params, "runtime_seconds": round(time.perf_counter() - t0, 3), "results": summarise(rows)}
