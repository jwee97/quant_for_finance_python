"""Benchmark harness for the expensive methods (MASTER_SPEC section 21, "Benchmark expensive methods before and after optimisation"; "Profiling").

``python scripts/benchmark_methods.py`` times each method in :data:`BENCHMARKS` with fixed seeds and sizes, writes ``reports/benchmarks.json`` and prints a table.

Protocol (so that a number can be reproduced and a claim checked):
* every benchmark builds its input from a seed; the input is built OUTSIDE the timed region;
* one untimed warm-up call, then ``repeats`` timed calls with ``time.perf_counter``; the report gives the median, the minimum and the inter-quartile range, not a single run;
* memory is the peak Python allocation (``tracemalloc``) of one extra call (NumPy allocations are traced; BLAS workspaces are not);
* a result *fingerprint* (SHA-256 of the result's floats at full precision) is stored, so "bit-identical before and after" is a comparison of two strings;
* a benchmark that has a ``reference`` (the implementation as it was before an optimisation, kept in :mod:`scripts.benchmark_reference`) is run in both versions in the same process, in
  alternating order, and the report gives the speed-up and whether the two results are identical or, if not, the largest absolute / relative difference. An optimisation is claimed only when
  the difference is within the tolerance stated by the benchmark.
* the machine is shared: the 1-minute load average before the run and the CPU count are stored, and a speed-up is reported with the spread of the repeats so that noise is visible.

Options: ``--only NAME`` (repeatable), ``--repeats N``, ``--quick`` (smaller sizes, for the test suite), ``--profile NAME`` (print the 12 most expensive functions by cumulative time), ``--out PATH``.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import os
import platform
import pstats
import statistics
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def fingerprint(obj) -> str:
    """SHA-256 over every float in a (nested) result at full precision; arrays, scalars, lists, dicts and dataclass-like objects with ``__dict__`` are walked in a fixed order."""
    h = hashlib.sha256()

    def walk(x):
        if x is None:
            h.update(b"N")
        elif isinstance(x, (bool, np.bool_)):
            h.update(b"B1" if x else b"B0")
        elif isinstance(x, (int, np.integer)):
            h.update(b"I" + str(int(x)).encode())
        elif isinstance(x, (float, np.floating)):
            h.update(b"F" + float(x).hex().encode())
        elif isinstance(x, str):
            h.update(b"S" + x.encode())
        elif isinstance(x, np.ndarray):
            h.update(b"A" + str(x.shape).encode() + str(x.dtype).encode())
            if x.dtype.kind in "fc":
                h.update(np.ascontiguousarray(x).tobytes())
            else:
                for v in x.ravel().tolist():
                    walk(v)
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                walk(str(k))
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(b"L" + str(len(x)).encode())
            for v in x:
                walk(v)
        elif hasattr(x, "__dict__"):
            walk(vars(x))
        elif hasattr(x, "to_numpy"):
            walk(x.to_numpy())
        else:
            h.update(b"R" + repr(x).encode())

    walk(obj)
    return h.hexdigest()


def max_difference(a, b) -> tuple[float, float]:
    """(largest absolute difference, largest relative difference) over the floats of two results with the same structure; (inf, inf) when the structures differ."""
    diffs: list[tuple[float, float]] = []

    def walk(x, y) -> bool:
        if isinstance(x, dict) and isinstance(y, dict):
            return set(x) == set(y) and all(walk(x[k], y[k]) for k in x)
        if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            return len(x) == len(y) and all(walk(p, q) for p, q in zip(x, y))
        if hasattr(x, "__dict__") and hasattr(y, "__dict__") and not isinstance(x, np.ndarray):
            return walk(vars(x), vars(y))
        if hasattr(x, "to_numpy"):
            x = x.to_numpy()
        if hasattr(y, "to_numpy"):
            y = y.to_numpy()
        try:
            xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        except (TypeError, ValueError):
            return x == y
        if xa.shape != ya.shape:
            return False
        both_nan = np.isnan(xa) & np.isnan(ya)
        d = np.abs(np.where(both_nan, 0.0, xa - ya))
        scale = np.maximum(np.abs(xa), np.abs(ya))
        rel = np.where(scale > 0, d / np.where(scale > 0, scale, 1.0), 0.0)
        if d.size:
            diffs.append((float(np.nanmax(d)), float(np.nanmax(rel))))
        return True

    if not walk(a, b):
        return float("inf"), float("inf")
    return (max(d for d, _ in diffs), max(r for _, r in diffs)) if diffs else (0.0, 0.0)


@dataclass
class Benchmark:
    name: str
    what: str
    setup: Callable[[bool], Callable[[], object]]                # setup(quick) -> the call to time (inputs already built from a seed)
    reference: Callable[[bool], Callable[[], object]] | None = None   # setup of the pre-optimisation implementation on the SAME inputs
    tolerance: tuple[float, float] = (0.0, 0.0)                  # (absolute, relative) allowed between reference and current; (0, 0) means bit-identical
    sizes: dict = field(default_factory=dict)                    # documented sizes (for the report)


def _timed(call: Callable[[], object], repeats: int) -> tuple[list[float], object]:
    out = None
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = call()
        times.append(time.perf_counter() - t)
    return times, out


def _summary(times: list[float]) -> dict:
    q = statistics.quantiles(times, n=4) if len(times) >= 4 else [min(times), statistics.median(times), max(times)]
    return {"median_s": statistics.median(times), "min_s": min(times), "iqr_s": q[2] - q[0], "repeats": len(times)}


def run_one(b: Benchmark, quick: bool, repeats: int) -> dict:
    cur = b.setup(quick)
    cur()                                                                              # warm-up (imports, caches, BLAS pool start)
    row: dict = {"name": b.name, "what": b.what, "sizes": b.sizes.get("quick" if quick else "full", b.sizes), "tolerance": list(b.tolerance)}
    if b.reference is None:
        times, res = _timed(cur, repeats)
        row["current"] = _summary(times) | {"fingerprint": fingerprint(res)}
    else:
        ref = b.reference(quick)
        ref()
        t_cur, t_ref = [], []
        r_cur = r_ref = None
        for i in range(repeats):                                                       # alternate, so that a drift of the machine's load hits both
            order = (("cur", cur), ("ref", ref)) if i % 2 == 0 else (("ref", ref), ("cur", cur))
            for tag, fn in order:
                t = time.perf_counter()
                res = fn()
                dt = time.perf_counter() - t
                if tag == "cur":
                    t_cur.append(dt)
                    r_cur = res
                else:
                    t_ref.append(dt)
                    r_ref = res
        ab, rel = max_difference(r_cur, r_ref)
        same = fingerprint(r_cur) == fingerprint(r_ref)
        row["reference"] = _summary(t_ref) | {"fingerprint": fingerprint(r_ref)}
        row["current"] = _summary(t_cur) | {"fingerprint": fingerprint(r_cur)}
        row["speedup_median"] = row["reference"]["median_s"] / row["current"]["median_s"]
        row["speedup_min"] = row["reference"]["min_s"] / row["current"]["min_s"]
        row["bit_identical"] = bool(same)
        row["max_abs_difference"], row["max_rel_difference"] = ab, rel
        row["within_tolerance"] = bool(same or (ab <= b.tolerance[0] or rel <= b.tolerance[1]))
    def peak(fn) -> float:
        tracemalloc.start()
        fn()
        mb = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        return mb

    row["peak_python_mb"] = peak(cur)
    if b.reference is not None:
        row["reference_peak_python_mb"] = peak(ref)
    return row


def profile(b: Benchmark, quick: bool, top: int = 12) -> str:
    call = b.setup(quick)
    call()
    pr = cProfile.Profile()
    pr.enable()
    call()
    pr.disable()
    import io
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(top)
    return s.getvalue()


# --------------------------------------------------------------------------------------------------------------------------------- the benchmarks
def _betting_cs(quick: bool, impl: str = "current"):
    from src.validation import sequential as sq
    n = 400 if quick else 6000
    x = np.random.default_rng(1).uniform(-0.9, 0.9, n) + 0.1
    grid = 201 if quick else 401
    if impl == "current":
        return lambda: sq.confidence_sequence_betting(x, -1.0, 1.0, alpha=0.05, grid=grid).__dict__
    from scripts import benchmark_reference as ref
    return lambda: ref.confidence_sequence_betting(x, -1.0, 1.0, alpha=0.05, grid=grid).__dict__


def _peeking(quick: bool):
    from src.validation import sequential_sim as sim
    return lambda: sim.peeking_type1(n_sims=30 if quick else 120, n_max=200 if quick else 400, seed=11)


def _bocpd(quick: bool, impl: str = "current"):
    from src.models import regime_bayes as rb
    x = np.random.default_rng(2).standard_normal(600 if quick else 3000)
    x[len(x) // 2:] += 1.5

    def call():
        out = rb.run_bocpd(x, rb.prior_from_sample(x[:100], kind="student_t"), rb.ConstantHazard(100.0), max_run=300)
        return {"cp_prob": out.cp_prob, "expected_run_length": out.expected_run_length, "log_marginal": out.log_marginal, "truncated_mass": out.truncated_mass}

    if impl == "current":
        return call

    def reference():                                                                   # the same recursion with scipy's logsumexp, as it was before the lean version
        from scipy.special import logsumexp as scipy_lse
        saved = rb.logsumexp
        rb.logsumexp = lambda a: float(scipy_lse(a))
        try:
            return call()
        finally:
            rb.logsumexp = saved

    return reference


def _nls(quick: bool, impl: str = "current"):
    from src.portfolio import cov_advanced as ca
    p, n = (60, 240) if quick else (250, 750)
    x = np.random.default_rng(3).standard_normal((n, p)) @ np.random.default_rng(4).standard_normal((p, p)) * 0.01
    return lambda: ca.analytical_nonlinear_shrinkage(x).cov


def _hawkes_fit(quick: bool, impl: str = "current"):
    from src.microstructure import hawkes as hk
    from src.microstructure import hawkes_sim as hs
    p = hk.HawkesParams.simple([0.5, 0.7], [[0.3, 0.1], [0.2, 0.4]], [[2.0, 3.0], [4.0, 5.0]])
    data = hs.simulate_hawkes(p, T=150.0 if quick else 600.0, seed=5)
    fit = hk.fit_mle if impl == "current" else hk.fit_mle.__wrapped__                 # the reference is the fit without the single-thread BLAS context
    return lambda: fit(data, kernel="exp").params.mu


def _hawkes_sim(quick: bool):
    from src.microstructure import hawkes as hk
    from src.microstructure import hawkes_sim as hs
    p = hk.HawkesParams.simple([0.5, 0.7], [[0.3, 0.1], [0.2, 0.4]], [[2.0, 3.0], [4.0, 5.0]])
    return lambda: [t.copy() for t in hs.simulate_hawkes(p, T=400.0 if quick else 4000.0, seed=5).times]


def _engine_qp(quick: bool, impl: str = "current"):
    import pandas as pd
    from src.portfolio.engine import core
    n = 25 if quick else 80
    rng = np.random.default_rng(6)
    a = rng.standard_normal((n, n)) * 0.05
    cov = pd.DataFrame(a @ a.T + np.eye(n) * 0.01, index=[f"A{i}" for i in range(n)], columns=[f"A{i}" for i in range(n)])
    mu = pd.Series(rng.standard_normal(n) * 0.01, index=cov.index)
    cons = core.EngineConstraints(min_weight=-0.1, max_weight=0.2, gross_leverage=1.6, net_exposure=1.0)
    fn = core.solve if impl == "current" else core._solve                              # the reference is the solve WITHOUT the single-thread BLAS context around it (the previous setting covered only two inner steps above 120 variables)
    obj = core.Objective(cov=cov, mu=mu, risk_aversion=5.0)
    if impl == "current":
        return lambda: fn(obj, cons).weights.to_numpy()
    return lambda: fn(obj, cons, tol=1e-7).weights.to_numpy()


def _blas_contention(quick: bool):
    """A 320 x 320 Cholesky repeated, in the engine's own BLAS setting (``blas_serial``)."""
    from src.portfolio.engine.core import blas_serial
    a = np.random.default_rng(7).standard_normal((320, 320))
    m = a @ a.T + 320 * np.eye(320)
    reps = 40 if quick else 400

    def call():
        with blas_serial():
            r = None
            for _ in range(reps):
                r = np.linalg.cholesky(m)
        return r

    return call


def _registry() -> dict[str, Benchmark]:
    from scripts import benchmark_reference as ref  # noqa: F401  (imported to fail early if it is missing)
    reg = [
        Benchmark("confidence_sequence_betting", "betting confidence sequence for a mean, n observations x grid points (validation.sequential)", lambda q: _betting_cs(q, "current"), lambda q: _betting_cs(q, "reference"),
                  tolerance=(1e-12, 1e-12), sizes={"full": {"n": 6000, "grid": 401}, "quick": {"n": 400, "grid": 201}}),
        Benchmark("peeking_type1", "Monte Carlo of four sequential procedures (validation.sequential_sim)", _peeking, sizes={"full": {"n_sims": 120, "n_max": 400}, "quick": {"n_sims": 30, "n_max": 200}}),
        Benchmark("bocpd", "Bayesian online change-point detection, Student-t, max_run 300 (models.regime_bayes)", lambda q: _bocpd(q, "current"), lambda q: _bocpd(q, "reference"), tolerance=(1e-12, 1e-12), sizes={"full": {"n": 3000}, "quick": {"n": 600}}),
        Benchmark("nonlinear_shrinkage", "analytical nonlinear shrinkage of a covariance matrix (portfolio.cov_advanced)", _nls, sizes={"full": {"p": 250, "n": 750}, "quick": {"p": 60, "n": 240}}),
        Benchmark("hawkes_fit_mle", "maximum likelihood fit of a 2-dimensional exponential Hawkes process (microstructure.hawkes); reference = without the single-thread BLAS context", lambda q: _hawkes_fit(q, "current"), lambda q: _hawkes_fit(q, "reference"), tolerance=(1e-10, 1e-10), sizes={"full": {"T": 600}, "quick": {"T": 150}}),
        Benchmark("hawkes_simulate", "thinning simulation of a 2-dimensional Hawkes process (microstructure.hawkes_sim)", _hawkes_sim, sizes={"full": {"T": 4000}, "quick": {"T": 400}}),
        Benchmark("portfolio_engine_qp", "constrained mean-variance QP, interior point with KKT certificate (portfolio.engine.core); reference = without the single-thread BLAS context", lambda q: _engine_qp(q, "current"), lambda q: _engine_qp(q, "reference"), tolerance=(1e-12, 1e-12), sizes={"full": {"n_assets": 80}, "quick": {"n_assets": 25}}),
        Benchmark("blas_serial_cholesky", "320 x 320 Cholesky x400 inside blas_serial (the engine's BLAS setting)", _blas_contention, sizes={"full": {"reps": 400}, "quick": {"reps": 40}}),
    ]
    return {b.name: b for b in reg}


def blas_study(quick: bool = False) -> dict:
    """The evidence behind the BLAS policy of ``src/utils/threads.py`` (measured on THIS machine at THIS load; the load average is stored with it):

    * ``enter_exit_ms``: the cost of entering and leaving the single-thread context;
    * ``engine_sweep``: the engine QP for several sizes with and without the context (the speed-up is large only when the cores are shared);
    * ``concurrent_matmul``: a second thread multiplying 700 x 700 matrices while the first holds the context: the process-wide price of the limit (BLAS has no per-thread setting)."""
    import threading
    import pandas as pd
    from src.portfolio.engine import core
    from src.utils.threads import blas_serial
    out: dict = {"load_average_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None}

    def med(f, k=5):
        ts = []
        for _ in range(k):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    def enter():
        with blas_serial():
            pass

    out["enter_exit_ms"] = 1000 * med(enter, 30)
    rows = []
    for n in ((10, 25) if quick else (10, 25, 50, 80, 120)):
        rng = np.random.default_rng(6)
        a = rng.standard_normal((n, n)) * 0.05
        idx = [f"A{i}" for i in range(n)]
        cov = pd.DataFrame(a @ a.T + np.eye(n) * 0.01, index=idx, columns=idx)
        obj = core.Objective(cov=cov, mu=pd.Series(rng.standard_normal(n) * 0.01, index=idx), risk_aversion=5.0)
        cons = core.EngineConstraints(min_weight=-0.1, max_weight=0.2, gross_leverage=1.6, net_exposure=1.0)
        w_with = core.solve(obj, cons).weights.to_numpy()
        w_without = core._solve(obj, cons, tol=1e-7).weights.to_numpy()
        rows.append({"n_assets": n, "without_ms": 1000 * med(lambda: core._solve(obj, cons, tol=1e-7), 3), "with_ms": 1000 * med(lambda: core.solve(obj, cons), 3),
                     "weights_max_abs_difference": float(np.abs(w_with - w_without).max())})
    out["engine_sweep"] = rows
    m = np.random.default_rng(1).standard_normal((700, 700))
    reps = 6 if quick else 20

    def work():
        t = time.perf_counter()
        for _ in range(reps):
            m @ m
        return time.perf_counter() - t

    alone = statistics.median([work() for _ in range(3)])
    holding, stop, result = threading.Event(), threading.Event(), []

    def holder():
        with blas_serial():
            holding.set()
            stop.wait(60)

    th = threading.Thread(target=holder)
    th.start()
    holding.wait(10)
    try:
        result = [work() for _ in range(3)]
    finally:
        stop.set()
        th.join()
    out["concurrent_matmul"] = {"alone_s": alone, "while_another_thread_holds_the_context_s": statistics.median(result), "ratio": statistics.median(result) / alone}
    return out


DOC = ROOT / "docs" / "engineering_architecture.md"
BEGIN, END = "<!-- benchmarks:begin -->", "<!-- benchmarks:end -->"


def render_table(report: dict) -> str:
    """The benchmark tables of ``docs/engineering_architecture.md``, generated from the report so that the document cannot disagree with it."""
    env = report["environment"]
    lines = [f"Measured at commit `{env.get('commit', '')}` on {env['cpu_count']} CPUs, Python {env['python']}, NumPy {env['numpy']}, 1-minute load average {env['load_average_1m']:.1f} at the start ({'quick sizes' if report['quick'] else 'full sizes'}; "
             f"`OMP_NUM_THREADS={env.get('omp_num_threads')}`). The machine was shared, so read the spread (inter-quartile range) beside every median.", "",
             "| Method | Size | Reference median (ms) | Current median (ms) | Speed-up | Identical | Max abs diff | Peak MB ref -> now |", "|---|---|---|---|---|---|---|---|"]
    for r in report["benchmarks"]:
        size = ", ".join(f"{k}={v}" for k, v in r["sizes"].items())
        if "reference" in r:
            lines.append(f"| {r['name']} | {size} | {r['reference']['median_s'] * 1000:.1f} (iqr {r['reference']['iqr_s'] * 1000:.1f}) | {r['current']['median_s'] * 1000:.1f} (iqr {r['current']['iqr_s'] * 1000:.1f}) | x{r['speedup_median']:.2f} | "
                         f"{'bit-identical' if r['bit_identical'] else 'within tolerance' if r['within_tolerance'] else 'NOT within tolerance'} | {r['max_abs_difference']:.1e} | {r['reference_peak_python_mb']:.1f} -> {r['peak_python_mb']:.1f} |")
        else:
            lines.append(f"| {r['name']} | {size} | - | {r['current']['median_s'] * 1000:.1f} (iqr {r['current']['iqr_s'] * 1000:.1f}) | - | - | - | {r['peak_python_mb']:.1f} |")
    study = report.get("blas_study")
    if study:
        lines += ["", f"BLAS policy study (load average {study['load_average_1m']:.1f}): entering and leaving `blas_serial` costs {study['enter_exit_ms']:.2f} ms. Constrained QP, median over 3 solves:", "", "| Assets | Without the context (ms) | With it (ms) | Weights max abs difference |", "|---|---|---|---|"]
        for row in study["engine_sweep"]:
            lines.append(f"| {row['n_assets']} | {row['without_ms']:.1f} | {row['with_ms']:.1f} | {row['weights_max_abs_difference']:.1e} |")
        cm = study["concurrent_matmul"]
        lines += ["", f"Price of the process-wide limit: a second thread multiplying 700 x 700 matrices took {cm['alone_s']:.3f} s alone and {cm['while_another_thread_holds_the_context_s']:.3f} s while another thread held the context (x{cm['ratio']:.2f})."]
    return "\n".join(lines)


def write_doc(report: dict) -> None:
    text = DOC.read_text(encoding="utf-8") if DOC.exists() else ""
    if BEGIN in text and END in text:
        text = text[: text.index(BEGIN) + len(BEGIN)] + "\n" + render_table(report) + "\n" + text[text.index(END):]
        DOC.write_text(text, encoding="utf-8")


def environment() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ""
    return {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(), "cpu_count": os.cpu_count(), "load_average_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "commit": commit}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", action="append", default=None)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--blas-study", action="store_true", help="also run the BLAS policy study (slower)")
    ap.add_argument("--write-doc", action="store_true", help="write the tables into docs/engineering_architecture.md (between the benchmark markers)")
    ap.add_argument("--render-doc", action="store_true", help="re-render the document tables from the committed reports/benchmarks.json and exit")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "benchmarks.json")
    args = ap.parse_args(argv)
    if args.render_doc:
        write_doc(json.loads((ROOT / "reports" / "benchmarks.json").read_text(encoding="utf-8")))
        return 0
    reg = _registry()
    if args.profile:
        print(profile(reg[args.profile], args.quick))
        return 0
    names = args.only or list(reg)
    unknown = [n for n in names if n not in reg]
    if unknown:
        print("unknown benchmark(s):", unknown, "known:", list(reg))
        return 2
    rows = [run_one(reg[n], args.quick, args.repeats) for n in names]
    report = {"environment": environment(), "quick": bool(args.quick), "protocol": __doc__.split("Protocol")[1].split("Options")[0].strip(), "benchmarks": rows}
    if args.blas_study:
        report["blas_study"] = blas_study(args.quick)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    if args.write_doc:
        write_doc(report)
    for r in rows:
        line = f"{r['name']:<30} current {r['current']['median_s'] * 1000:10.1f} ms (min {r['current']['min_s'] * 1000:.1f}, iqr {r['current']['iqr_s'] * 1000:.1f}) peak {r['peak_python_mb']:.1f} MB"
        if "reference" in r:
            line += f" | reference {r['reference']['median_s'] * 1000:.1f} ms (peak {r['reference_peak_python_mb']:.1f} MB) | speed-up x{r['speedup_median']:.2f} | identical={r['bit_identical']} max abs diff {r['max_abs_difference']:.2e}"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
