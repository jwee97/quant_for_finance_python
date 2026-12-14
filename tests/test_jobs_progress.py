"""Progress fractions, estimates and cooperative cancellation of long library loops in background jobs (``App.submit_task`` + ``src.utils.cancellation``)."""

from __future__ import annotations

import threading
import time

import pytest

from src.utils import cancellation
from src.utils.config import load_config
from src.validation import sequential_sim as sim
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.test_webapp import _fetch
from tests.test_jobs_control import _default, _wait_status


@pytest.fixture()
def app(tmp_path):
    config = load_config()
    return App(config, builder=UniverseBuilder(config, TickerStore(tmp_path / "prices", fetch=_fetch), default_loader=_default), root=isolated_root(tmp_path / "root", config))


def test_a_fraction_reported_with_the_progress_message_is_kept_monotone_and_bounded(app):
    seen, gate = [], threading.Event()

    def work(progress):
        progress("a", 0.2)
        progress("b", 0.1)                      # never goes backwards
        progress("c", float("nan"))             # ignored
        progress("d", True)                     # a boolean is not a fraction
        progress("e", 7.0)                      # clamped
        gate.wait(10)
        return {"ok": 1}

    job = app.submit_task("fractions", work)["job"]
    end = time.time() + 20
    while time.time() < end and app.job(job)["message"] != "e":
        time.sleep(0.02)
    view = app.job(job)
    assert view["fraction"] == 1.0 and view["progress"]["fraction"] == 1.0
    gate.set()
    done = _wait_status(app, job, ("done",))
    assert done["fraction"] == 1.0 and "progress" not in done                       # no estimate for a job that is not running


def test_an_estimate_is_given_only_from_two_percent_and_is_roughly_linear(app):
    gate = threading.Event()

    def work(progress):
        progress("start", 0.01)
        time.sleep(0.4)
        progress("quarter", 0.25)
        gate.wait(10)
        return {}

    job = app.submit_task("eta", work)["job"]
    end = time.time() + 20
    while time.time() < end and app.job(job)["message"] != "quarter":
        time.sleep(0.02)
    p = app.job(job)["progress"]
    assert p["fraction"] == 0.25 and p["eta_seconds"] is not None
    elapsed = app.job(job)["elapsed"]
    assert abs(p["eta_seconds"] - 3 * elapsed) < 0.6 * elapsed + 1.0               # eta = run_for * (1 - f) / f with f = 0.25 (queueing time makes elapsed >= run_for)
    gate.set()
    _wait_status(app, job, ("done",))
    j2 = app.submit_task("low", lambda progress: (progress("x", 0.01), gate.wait(0.2), {})[2])["job"]
    time.sleep(0.1)
    assert app.job(j2).get("progress", {}).get("eta_seconds") is None
    _wait_status(app, j2, ("done",))


def test_library_code_without_the_progress_callback_reports_and_can_be_cancelled(app):
    started = threading.Event()

    def work(progress):
        started.set()
        return sim.peeking_type1(n_sims=100000, n_max=60, seed=3)                   # minutes of work if it were not stopped; no progress callback is used here

    job = app.submit_task("library loop", work)["job"]
    assert started.wait(20)
    end = time.time() + 30
    while time.time() < end and not (app.job(job).get("fraction") or 0) > 0:
        time.sleep(0.05)
    assert 0 < app.job(job)["fraction"] < 1 and "simulation" in app.job(job)["message"]
    t0 = time.time()
    app.jobs_cancel({"id": job})
    view = _wait_status(app, job, ("cancelled",), timeout=30)
    assert time.time() - t0 < 10 and view["result"] is None


def test_a_library_that_catches_exception_cannot_swallow_a_stop(app):
    started = threading.Event()

    def work(progress):
        started.set()
        for _ in range(2000):
            try:
                cancellation.checkpoint(0.1)
            except Exception:                                               # noqa: BLE001 - what a careless library does
                pass
            time.sleep(0.01)
        return {"finished": True}

    job = app.submit_task("careless", work)["job"]
    assert started.wait(20)
    time.sleep(0.1)
    app.jobs_cancel({"id": job})
    assert _wait_status(app, job, ("cancelled",), timeout=20)["result"] is None


def test_checkpoint_outside_a_job_is_a_no_op_and_the_seeded_result_is_identical_inside_a_job(app):
    cancellation.checkpoint(0.5, "nothing is listening")
    direct = sim.peeking_type1(n_sims=40, n_max=50, seed=5)
    job = app.submit_task("same numbers", lambda progress: sim.peeking_type1(n_sims=40, n_max=50, seed=5))["job"]
    inside = _wait_status(app, job, ("done",))["result"]
    import json
    assert inside == json.loads(json.dumps(direct))                                   # the job returns the same numbers, bit for bit, as a direct call


def test_garbage_fractions_are_ignored_by_checkpoint():
    got = []
    with cancellation.use(lambda f, n: got.append((f, n))):
        for bad in (float("nan"), float("inf"), True, -3.0, 3.0, 0.5):
            cancellation.checkpoint(bad, "x")
    assert [g[0] for g in got] == [None, None, None, 0.0, 1.0, 0.5]


def test_every_ticks_about_a_hundred_times_over_a_loop():
    got = []
    with cancellation.use(lambda f, n: got.append(f)):
        tick = cancellation.every(10_000)
        for i in range(10_000):
            tick(i)
    assert 99 <= len(got) <= 101 and got[0] == 0.0 and got[-1] < 1.0


def test_the_fraction_is_kept_in_the_job_record_on_disk_and_listed(app):
    gate = threading.Event()
    job = app.submit_task("listed", lambda progress: (progress("half", 0.5), gate.wait(10), {})[2])["job"]
    end = time.time() + 20
    while time.time() < end and app.job(job)["message"] != "half":
        time.sleep(0.02)
    row = next(r for r in app.jobs_list()["jobs"] if r["id"] == job)
    assert row["fraction"] == 0.5
    app.joblog.save(app.jobs[job].record(disk=True))
    assert app.joblog.get(job)["fraction"] == 0.5
    gate.set()
    _wait_status(app, job, ("done",))
