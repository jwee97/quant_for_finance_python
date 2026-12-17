"""Independent verification of MASTER_SPEC section 21: background jobs (progress, ETA, cooperative cancellation, recovery, races), the single-thread BLAS context, the benchmark equality claims and the route sweep.

Defects are pinned with strict xfail. Timing assertions are generous (shared machine) and measure latency, not speed-ups."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from src.utils import cancellation
from src.utils.config import load_config
from src.webapp.api import ACTIVE, App, Job, JobCancelled
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.test_jobs_control import _default, _wait_status
from tests.test_webapp import _fetch

ROOT = Path(__file__).resolve().parents[1]
BASE = "0ca38ef"


@pytest.fixture()
def app(tmp_path):
    config = load_config()
    a = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path / "prices", fetch=_fetch), default_loader=_default), root=isolated_root(tmp_path / "root", config))
    yield a


def _wait(pred, timeout=30.0, step=0.02):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False


# ====================================================================================================================== 4. progress / ETA
def test_job_advance_is_monotone_bounded_and_ignores_garbage_for_random_sequences():
    rng = np.random.default_rng(11)
    garbage = [None, True, False, float("nan"), float("inf"), -float("inf"), "x", [], {}, object(), 1e400 if False else 1e300, -5, 7, 0, 1]
    job = Job("p", "task")
    last, history = 0.0, []
    for i in range(3000):
        v = rng.choice(np.array(garbage + list(rng.uniform(-0.5, 1.5, 6)), dtype=object))
        job.advance(v, f"m{i}")
        f = job.fraction
        if f is not None:
            assert 0.0 <= f <= 1.0 and f >= last - 0.0
            last = f
        history.append(f)
    assert job.fraction == 1.0 or last == job.fraction


def test_job_advance_does_not_treat_numpy_bool_or_strings_as_fractions_edge_cases():
    job = Job("p", "task")
    job.advance(np.bool_(True), "a")            # numpy bool is not Python bool: documented rule is 'booleans are not fractions'
    # report, do not hide: the rule is implemented with isinstance(fraction, bool) only
    print("np.bool_(True) accepted as fraction:", job.fraction)
    job2 = Job("q", "task")
    job2.advance("0.5", "a")
    print("string '0.5' accepted as fraction:", job2.fraction)


@pytest.mark.xfail(strict=True, raises=(ValueError, TypeError, OverflowError), reason="DEFECT (minor): cancellation.checkpoint does float(fraction) unguarded, so a string / list / huge int raises inside the library loop (and kills the job), whereas Job.advance for the same garbage ignores it; the docstring promises only NaN/bool handling")
def test_checkpoint_ignores_every_kind_of_garbage_fraction_like_job_advance():
    got = []
    with cancellation.use(lambda f, n: got.append(f)):
        for bad in ("abc", [0.5], None, 10 ** 400, object()):
            cancellation.checkpoint(bad, "x")
    assert got == [None] * 5


def test_eta_rules_from_two_percent_only_while_running_and_consistent_with_linear_extrapolation(monkeypatch):
    j = Job("e", "task")
    j.status, j.started_at, j.created = "running", 1000.0, 990.0
    monkeypatch.setattr(time, "time", lambda: 1100.0)                    # 100 s since the work began
    j.fraction = 0.019
    assert j.progress_view()["eta_seconds"] is None
    j.fraction = 0.02
    assert j.progress_view()["eta_seconds"] == pytest.approx(100 * 0.98 / 0.02, abs=0.1)
    j.fraction = 0.5
    assert j.progress_view()["eta_seconds"] == pytest.approx(100.0, abs=0.1)
    j.fraction = 1.0
    assert j.progress_view()["eta_seconds"] == 0.0
    for st in ("queued", "done", "error", "cancelled", "interrupted"):
        j.status = st
        assert j.progress_view() is None, st
    j.status, j.fraction = "running", None
    assert j.progress_view() is None                                     # no estimate without a fraction


def test_eta_base_is_the_start_of_the_work_not_the_queueing_time(monkeypatch):
    j = Job("e", "task")
    j.status, j.created, j.started_at, j.fraction = "running", 0.0, 900.0, 0.5
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    assert j.progress_view()["eta_seconds"] == pytest.approx(100.0, abs=0.1)      # 100 s of work at 50% -> 100 s left (not 1000)


def test_fractions_observed_by_a_poller_during_a_real_job_are_monotone_and_the_list_agrees(app):
    gate = threading.Event()

    def work(progress):
        for i in range(1, 21):
            progress(f"step {i}", i / 20)
            time.sleep(0.02)
        gate.wait(10)
        return {"n": 1}

    jid = app.submit_task("poll", work)["job"]
    seen = []
    end = time.time() + 20
    while time.time() < end:
        v = app.job(jid)
        if v["fraction"] is not None:
            seen.append(v["fraction"])
            row = next(r for r in app.jobs_list()["jobs"] if r["id"] == jid)
            assert row["fraction"] is None or row["fraction"] <= 1.0
        if v["fraction"] == 1.0:
            break
        time.sleep(0.005)
    assert seen == sorted(seen) and seen[-1] == 1.0
    gate.set()
    _wait_status(app, jid, ("done",))


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, API inconsistency): /api/job/<id> reports fraction 1.0 for a finished job but /api/jobs and the on-disk record keep the last REPORTED fraction (0.5 here)")
def test_a_finished_job_has_the_same_fraction_in_the_list_and_in_the_job_view(app):
    jid = app.submit_task("half", lambda progress: (progress("half", 0.5), {"ok": 1})[1])["job"]
    v = _wait_status(app, jid, ("done",))
    row = next(r for r in app.jobs_list()["jobs"] if r["id"] == jid)
    assert v["fraction"] == row["fraction"]


# ====================================================================================================================== cancellation
def test_cancelled_is_a_baseexception_and_jobcancelled_derives_from_it():
    assert issubclass(cancellation.Cancelled, BaseException) and not issubclass(cancellation.Cancelled, Exception)
    assert issubclass(JobCancelled, cancellation.Cancelled)


@pytest.mark.parametrize("sim_name, kwargs", [
    ("peeking_type1", {"n_sims": 200000, "n_max": 60, "seed": 3}),
    ("power_and_delay", {"n_sims": 100000, "n_max": 60, "seed": 3}),
    ("online_fdr", {"n_sims": 100000, "n_tests": 30, "seed": 3}),
    ("var_es_backtests", {"n_sims": 100000, "n": 60, "seed": 3}),
])
def test_each_checkpointed_simulation_stops_within_seconds_of_a_cancel_and_leaves_no_result(app, sim_name, kwargs):
    from src.validation import sequential_sim as sim
    started = threading.Event()

    def work(progress):
        started.set()
        return getattr(sim, sim_name)(**kwargs)

    jid = app.submit_task(sim_name, work)["job"]
    assert started.wait(30)
    assert _wait(lambda: (app.job(jid).get("fraction") or 0) > 0, 60)
    f0 = app.job(jid)["fraction"]
    t0 = time.time()
    r = app.jobs_cancel({"id": jid})
    assert r["id"] == jid
    v = _wait_status(app, jid, ("cancelled",), timeout=30)
    assert time.time() - t0 < 10 and v["result"] is None and f0 < 1.0
    assert app.jobs_cancel.__self__ is app


def test_checkpoint_insertions_did_not_change_the_numbers_of_the_four_simulations_versus_the_base_source(tmp_path):
    """The sequential_sim loops were edited to call checkpoint: results must be bit-identical to the base module (RNG consumption untouched), inside and outside a job."""
    base_src = subprocess.run(["git", "show", f"{BASE}:src/validation/sequential_sim.py"], cwd=ROOT, capture_output=True, text=True)
    if base_src.returncode:
        pytest.skip("base not available")
    from src.validation import sequential_sim as new
    import types
    old = types.ModuleType("src.validation._old_sequential_sim")
    old.__package__ = "src.validation"
    exec(compile(base_src.stdout, "old_sequential_sim", "exec"), old.__dict__)
    calls = [("peeking_type1", dict(n_sims=60, n_max=80, seed=2)), ("power_and_delay", dict(n_sims=40, n_max=80, seed=2)), ("online_fdr", dict(n_sims=40, n_tests=60, seed=2)), ("var_es_backtests", dict(n_sims=40, n=200, seed=2))]
    for name, kw in calls:
        a, b = getattr(old, name)(**kw), getattr(new, name)(**kw)
        assert json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float), name
        got = []
        with cancellation.use(lambda f, n: got.append(f)):
            c = getattr(new, name)(**kw)
        assert json.dumps(c, sort_keys=True, default=float) == json.dumps(a, sort_keys=True, default=float), name + " (inside a hook)"
        assert got and all(0 <= x <= 1 for x in got if x is not None)


def test_results_inside_the_job_queue_equal_results_outside_for_the_four_simulations(app):
    from src.validation import sequential_sim as sim
    calls = [("peeking_type1", dict(n_sims=50, n_max=60, seed=9)), ("power_and_delay", dict(n_sims=30, n_max=60, seed=9)), ("online_fdr", dict(n_sims=30, n_tests=40, seed=9)), ("var_es_backtests", dict(n_sims=30, n=150, seed=9))]
    for name, kw in calls:
        direct = json.loads(json.dumps(getattr(sim, name)(**kw), default=float))
        jid = app.submit_task(name, lambda progress, name=name, kw=kw: getattr(sim, name)(**kw))["job"]
        inside = _wait_status(app, jid, ("done",), timeout=60)["result"]
        assert inside == direct, name


def test_cancel_endpoint_semantics_unknown_finished_double_and_queued(app):
    with pytest.raises(Exception, match="not going in this app"):
        app.jobs_cancel({"id": "deadbeef0000"})
    with pytest.raises(Exception):
        app.jobs_cancel({})
    done = app.submit_task("fast", lambda progress: {"x": 1})["job"]
    _wait_status(app, done, ("done",))
    with pytest.raises(Exception, match="already done"):
        app.jobs_cancel({"id": done})
    gate, started = threading.Event(), threading.Event()
    blocker = app.submit_task("blocker", lambda progress: (started.set(), gate.wait(30), {})[2])["job"]
    assert started.wait(20)
    queued_ran = []
    queued = app.submit_task("queued", lambda progress: queued_ran.append(1) or {})["job"]
    assert app.job(queued)["status"] == "queued"
    r = app.jobs_cancel({"id": queued})
    assert r["status"] == "cancelled"                                      # taken off the queue at once
    r1 = app.jobs_cancel({"id": blocker})
    r2 = app.jobs_cancel({"id": blocker})                                  # a double cancel of a running job is idempotent
    assert r1["status"] == r2["status"] == "running" or r2["status"] == "cancelled"
    # the blocker never reports progress: it finishes when its gate opens and the result is discarded
    gate.set()
    v = _wait_status(app, blocker, ("cancelled",), timeout=30)
    assert v["result"] is None and "discarded" in v["message"]
    time.sleep(0.3)
    assert queued_ran == []
    assert app.job(queued)["status"] == "cancelled"
    with pytest.raises(Exception, match="already cancelled"):
        app.jobs_cancel({"id": blocker})


def test_progress_after_cancel_raises_and_does_not_advance_the_fraction(app):
    state = {}
    started, release = threading.Event(), threading.Event()

    def work(progress):
        progress("a", 0.1)
        started.set()
        release.wait(20)
        try:
            progress("b", 0.9)
        except JobCancelled:
            state["raised"] = True
            raise
        return {}

    jid = app.submit_task("after", work)["job"]
    assert started.wait(20)
    app.jobs_cancel({"id": jid})
    release.set()
    v = _wait_status(app, jid, ("cancelled",))
    assert state.get("raised") and v["fraction"] == 0.1


def test_cancel_races_many_short_jobs_every_job_reaches_a_consistent_terminal_state(app):
    ids = []
    for i in range(40):
        def work(progress, i=i):
            for k in range(20):
                progress(f"{k}", k / 20)
                time.sleep(0.002)
            return {"i": i}
        ids.append(app.submit_task(f"race{i}", work)["job"])
    rng = np.random.default_rng(4)
    for jid in ids:
        time.sleep(float(rng.uniform(0, 0.03)))
        try:
            app.jobs_cancel({"id": jid})
            if rng.random() < 0.5:
                app.jobs_cancel({"id": jid})
        except Exception:      # noqa: BLE001 - already finished
            pass
    assert _wait(lambda: all(app.job(j)["status"] not in ACTIVE for j in ids), 90)
    for jid in ids:
        v = app.job(jid)
        assert v["status"] in ("done", "cancelled"), v
        if v["status"] == "cancelled":
            assert v["result"] is None, "a cancelled job kept a result"
        else:
            assert v["result"] is not None and v["fraction"] == 1.0


def test_a_job_that_finishes_exactly_while_being_cancelled_never_keeps_a_half_result(app):
    for n in range(15):
        gate = threading.Event()
        jid = app.submit_task(f"edge{n}", lambda progress: (gate.wait(10), {"r": 1})[1])["job"]
        _wait(lambda: app.job(jid)["status"] == "running", 20)
        t = threading.Thread(target=lambda: gate.set())
        def _cancel():
            try:
                app.jobs_cancel({"id": jid})
            except Exception:      # noqa: BLE001 - it finished first: "already done"
                pass

        t2 = threading.Thread(target=_cancel)
        t.start(); t2.start(); t.join(); t2.join()
        v = _wait_status(app, jid, ("done", "cancelled", "error"), timeout=30)
        assert (v["status"] == "done" and v["result"] == {"r": 1}) or (v["status"] == "cancelled" and v["result"] is None), v


def test_restart_recovery_marks_a_job_of_a_dead_app_interrupted_and_keeps_its_fraction(app, tmp_path):
    """An 'other process' record with no sign of life: the list and the job view mark it interrupted, with the fraction and last message kept."""
    rec = {"id": "0123456789ab", "label": "orphan", "kind": "task", "status": "running", "message": "step 7", "error": None, "created": time.time() - 500, "finished": None, "ref": None, "fraction": 0.37, "session": None, "retry_of": None}
    app.joblog.save(rec)
    path = app.joblog.directory / "0123456789ab.json"
    data = json.loads(path.read_text())
    data.update({"pid": 999999, "process": "some-other-process", "updated": time.time() - 3600})
    path.write_text(json.dumps(data))
    rows = {r["id"]: r for r in app.jobs_list()["jobs"]}
    assert rows["0123456789ab"]["status"] == "interrupted" and rows["0123456789ab"]["fraction"] == 0.37 and "step 7" in (rows["0123456789ab"]["message"] or "")
    assert app.job("0123456789ab")["status"] == "interrupted" and app.job("0123456789ab")["fraction"] == 0.37
    assert rows["0123456789ab"]["cancellable"] is False
    with pytest.raises(Exception):
        app.jobs_cancel({"id": "0123456789ab"})                              # it is not going in this app: no pretence of stopping it


def test_a_second_app_on_the_same_root_reads_the_fraction_of_the_first_apps_job(app):
    gate = threading.Event()
    jid = app.submit_task("persist", lambda progress: (progress("three quarters", 0.75), gate.wait(30), {})[2])["job"]
    _wait(lambda: app.job(jid)["message"] == "three quarters", 20)
    app.jobs[jid].save()
    config = load_config()
    other = App(config, builder=app.builder, root=app.root)
    row = next((r for r in other.jobs_list()["jobs"] if r["id"] == jid), None)
    assert row is not None and row["fraction"] == 0.75 and row["status"] in ("running", "interrupted")
    gate.set()
    _wait_status(app, jid, ("done",))


def test_cooperative_cancellation_a_job_that_never_reports_is_not_stopped_but_its_result_is_dropped(app):
    gate = threading.Event()
    jid = app.submit_task("silent", lambda progress: (gate.wait(30), {"v": 1})[1])["job"]
    _wait(lambda: app.job(jid)["status"] == "running", 20)
    app.jobs_cancel({"id": jid})
    time.sleep(0.5)
    assert app.job(jid)["status"] == "running"                               # documented limitation: nothing interrupts it
    gate.set()
    assert _wait_status(app, jid, ("cancelled",))["result"] is None


# ====================================================================================================================== 7. BLAS context
_BLAS_STRESS = textwrap.dedent('''
    import json, random, sys, threading, time
    import numpy as np, scipy.linalg
    from threadpoolctl import ThreadpoolController
    from src.utils.threads import blas_serial, _SerialBlas

    def state():
        return sorted((l.filepath.split("/")[-1], l.num_threads) for l in ThreadpoolController().select(user_api="blas").lib_controllers)

    libs = ThreadpoolController().select(user_api="blas").lib_controllers
    if len(libs) >= 2 and "asym" in sys.argv:
        libs[1].set_num_threads(2)                      # an asymmetric starting state: one library at 4 (or 1), the other at 2
    init = state()
    out = {"init": init, "problems": []}
    def check(tag):
        s = state()
        if s != init:
            out["problems"].append((tag, s))
    # 1. simple, nested, exception
    with blas_serial():
        inner = state()
        assert all(n == 1 for _, n in inner), inner
        with blas_serial():
            assert all(n == 1 for _, n in state())
        assert all(n == 1 for _, n in state()), "nested exit lifted the limit for the outer holder"
    check("nested")
    try:
        with blas_serial():
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    check("exception")
    # 2. overlapping threads, random order, 60 rounds
    rng = random.Random(1)
    for rnd in range(60):
        k = rng.randint(2, 5)
        gates = [threading.Event() for _ in range(k)]
        entered = [threading.Event() for _ in range(k)]
        order = list(range(k)); rng.shuffle(order)
        def holder(i):
            with blas_serial():
                entered[i].set()
                gates[i].wait(20)
        ts = [threading.Thread(target=holder, args=(i,)) for i in range(k)]
        for t in ts:
            t.start(); time.sleep(rng.random() * 0.003)
        for e in entered: e.wait(20)
        for i in order:
            gates[i].set(); time.sleep(rng.random() * 0.003)
        for t in ts: t.join()
        check(f"round{rnd}")
    # 3. the limit while the LAST holder is inside (A leaves first)
    a_in, b_in, a_go, b_go = (threading.Event() for _ in range(4))
    seen = {}
    def A():
        with blas_serial():
            a_in.set(); a_go.wait(20)
    def B():
        with blas_serial():
            b_in.set(); b_go.wait(20)
            seen["b_state_after_a_left"] = state()
    ta, tb = threading.Thread(target=A), threading.Thread(target=B)
    ta.start(); a_in.wait(); tb.start(); b_in.wait()
    a_go.set(); ta.join()
    time.sleep(0.05)
    seen["during_b"] = state()
    b_go.set(); tb.join()
    out["limit_while_b_inside_after_a_left"] = seen["during_b"]
    check("overlap-a-first")
    # 4. count bookkeeping
    out["count_after"] = _SerialBlas._count
    print(json.dumps(out))
''')


def _run_blas(env_extra, *args):
    env = {**os.environ, **env_extra}
    env.pop("OPENBLAS_NUM_THREADS", None)
    r = subprocess.run([sys.executable, "-c", _BLAS_STRESS, *args], cwd=ROOT, capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("omp", ["1", "4", "2"])
@pytest.mark.parametrize("asym", [False, True])
def test_blas_serial_restores_the_exact_per_library_state_after_nested_exception_and_overlapping_thread_use(omp, asym):
    out = _run_blas({"OMP_NUM_THREADS": omp}, *(["asym"] if asym else []))
    assert out["problems"] == [], out["problems"][:3]
    assert out["count_after"] == 0


@pytest.mark.xfail(strict=True, reason="DEFECT: the process-wide limit is lifted for a holder that is still inside as soon as an overlapping holder leaves first (each holder restores the counts it FOUND on entry): the remaining holder's BLAS runs multi-threaded again, which is exactly the contention the context exists to prevent")
def test_blas_serial_keeps_the_limit_for_the_remaining_holder_when_an_overlapping_holder_leaves_first():
    out = _run_blas({"OMP_NUM_THREADS": "4"})
    assert all(n == 1 for _, n in out["limit_while_b_inside_after_a_left"]), out["limit_while_b_inside_after_a_left"]


def test_blas_serial_decorator_is_transparent_for_return_values_exceptions_and_wrapped():
    from src.utils.threads import serial_blas

    @serial_blas
    def f(x):
        return x * 2

    assert f(3) == 6 and f.__wrapped__(3) == 6

    @serial_blas
    def g():
        raise KeyError("k")

    with pytest.raises(KeyError):
        g()


def test_portfolio_engine_solve_and_hawkes_fits_are_wrapped_not_whole_request_handlers(monkeypatch):
    from src.microstructure import hawkes
    from src.portfolio.engine import core
    from src.webapp import portfolio_engine_api
    assert hasattr(hawkes.fit_mle, "__wrapped__") and hasattr(hawkes.fit_penalised, "__wrapped__")
    entered = []

    class Spy:
        def __enter__(self):
            entered.append(1)

        def __exit__(self, *e):
            return False

    monkeypatch.setattr(core, "blas_serial", lambda *a, **k: Spy())
    monkeypatch.setattr(core, "_solve", lambda obj, cons, tol: "sentinel")
    assert core.solve(None) == "sentinel" and entered == [1]


@pytest.mark.xfail(strict=True, reason="DEFECT (documentation contradicts code): docs/engineering_architecture.md and src/utils/threads.py say the context is 'never around a whole request handler' / 'the previous wrapper in the portfolio API' was replaced, but src/webapp/portfolio_engine_api.py::_reply still wraps EVERY portfolio-lab analysis in blas_serial() (unchanged from the base)")
def test_no_whole_request_handler_is_wrapped_in_the_process_wide_blas_limit():
    from src.webapp import portfolio_engine_api
    assert "blas_serial" not in Path(portfolio_engine_api.__file__).read_text(encoding="utf-8")


_WORKER_PROBE = textwrap.dedent('''
    import sys, threading
    import numpy as np, scipy.linalg
    from threadpoolctl import ThreadpoolController
    from src.utils.threads import blas_serial
    def st(): return [l.num_threads for l in ThreadpoolController().select(user_api="blas").lib_controllers]
    if "main_first" in sys.argv:
        with blas_serial():
            pass
    res = {}
    def w():
        with blas_serial():
            res["inside"] = st()
            ev_in.set(); ev_go.wait(20)
    ev_in, ev_go = threading.Event(), threading.Event()
    t = threading.Thread(target=w); t.start(); ev_in.wait(20)
    res["other_thread_view_while_holder_inside"] = st()          # read from the MAIN thread while a worker holds the context
    ev_go.set(); t.join()
    res["after"] = st()
    import json; print(json.dumps(res))
''')


def _probe(*args):
    r = subprocess.run([sys.executable, "-c", _WORKER_PROBE, *args], cwd=ROOT, capture_output=True, text=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"})
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_limit_is_process_wide_while_a_worker_thread_holds_it_in_a_fresh_process():
    res = _probe()
    assert all(n == 1 for n in res["inside"]) and all(n == 1 for n in res["other_thread_view_while_holder_inside"])        # process-wide: the price the docs describe
    assert all(n == 4 for n in res["after"])


@pytest.mark.xfail(strict=True, reason="DEFECT / environment hazard: in this OpenBLAS build, once the MAIN thread has entered blas_serial (any script, test or benchmark that calls a solver from the main thread), set_num_threads(1) from a WORKER thread is ignored: the context reports 4 threads inside and the 'x30 under load' benefit is silently lost for jobs run on the pool thread. Measured also as cpu/wall 1.9 (unlimited) vs 1.0 (limited)")
def test_a_worker_thread_context_still_limits_blas_after_the_main_thread_used_it():
    res = _probe("main_first")
    assert all(n == 1 for n in res["inside"]), res


_RESTORE_RACE = textwrap.dedent('''
    import sys, threading, json
    import src.webapp.api, numpy.linalg, scipy.linalg
    from threadpoolctl import threadpool_info
    from src.utils import threads
    counts = lambda: [d["num_threads"] for d in threadpool_info() if d["user_api"] == "blas"]
    before = counts()
    bad = []
    for rnd in range(int(sys.argv[1])):
        barrier = threading.Barrier(3)
        def hold():
            with threads.blas_serial():
                barrier.wait(10); barrier.wait(10)
        ts = [threading.Thread(target=hold) for _ in range(3)]
        [t.start() for t in ts]; [t.join(30) for t in ts]
        if counts() != before:
            bad.append((rnd, counts())); break
    print(json.dumps({"before": before, "first_bad_round": bad}))
''')


@pytest.mark.xfail(strict=False, reason="DEFECT (intermittent; the implementer's restore fix is incomplete): three overlapping holders in worker threads sometimes leave BLAS at 1 thread for good (the final restore of the original count is ignored). Measured: first failing round after about 1 to 50 rounds; the implementer's own tests/test_benchmarks.py::test_the_blas_context_restores_the_original_limit_even_with_overlapping_holders (12 rounds) failed in 1 of 3 isolated runs and once inside a 184-test regression batch here. strict=False because the failure is a race (an XPASS must not fail the suite)")
def test_blas_serial_overlapping_worker_holders_always_restore_the_original_thread_counts():
    r = subprocess.run([sys.executable, "-c", _RESTORE_RACE, "400"], cwd=ROOT, capture_output=True, text=True, timeout=900, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0, r.stderr[-600:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["first_bad_round"] == [], out
