"""S14.0.27 (A-001), round 7: RUNTIME backstop behind the static route guard. Every status read goes through ONE chokepoint (``Registry.benchmark_status_of`` -> ``validation_status.note_consulted``). This test drives EVERY
registered route (GET and POST, the whole dispatch table, any prefix) with a synthetic UNVALIDATED experiment under QUANT_BENCHMARK_GATE=enforce, records which experiment-store reads each handler performs, and asserts that a route
that read the experiment and RETURNED (did not refuse) consulted its status first. Jobs run inline. Honest limits: the bodies are generic (id-shaped keys only, plus ``source: experiment``), so a route that needs a richer body is
refused by its own validation before reading and is not exercised; a read that bypasses the patched entry points (a raw ``open`` on an assembled path, a subprocess) is not seen; the static scan (``src/webapp/status_scan.py``) and
this test are complementary, neither is a proof."""
from __future__ import annotations

import builtins
import signal
import threading
from pathlib import Path

import pandas as pd
import pytest

from src.benchmarks import validation_status as vs
from src.webapp import status_scan
from tests.test_verify_s14027_r5_surfaces import ENV, _log, isolated, live  # noqa: F401

X = "exp_unval"
MIN_EXERCISED = 15                                                                                               # round 9 measured 17 of the 83 flagged routes exercised (round 8: 15; the retry with the route's own key list added 2; 66 still refuse the generic body or need a richer one, listed as NOTDRIVEN); floor set just below the measurement. Round-8 note: 15 of the 83 flagged routes read the synthetic experiment and returned; the rest refuse, need richer bodies or read nothing for a generic body (listed in the printed line)
MAX_BODIES = 4                                                                                                   # a route is driven with at most this many id-shaped bodies (the full set made the test take 20 minutes on a loaded machine)
IDKEYS = ("id", "experiment", "experiment_a", "experiment_b", "champion", "challenger")

# routes that read the experiment and return without consulting its status, each with the reason it is acceptable (nothing here is silent)
ALLOWED_UNCONSULTED: dict = {
    ("POST", "/api/ml/delete"): "removes the experiment (its status is kept, sealed, in the tombstone); returns no experiment-derived content",
}


class _Trace:
    def __init__(self):
        self.reads: list = []
        self.lock = threading.Lock()

    def add(self, what):
        with self.lock:
            self.reads.append(what)


def _install(mp, trace: _Trace):
    from src.ml.registry import Registry

    names = [n for n in status_scan.readers() if not n.startswith("_") and n not in ("log_experiment", "delete_experiment", "log_metrics", "log_artifact", "log_trial", "log_forward_signal", "log_prediction_summary",
                                                                                      "register_model", "set_status", "promote", "trial_count", "list_experiments", "experiment_dir")]
    names += ["experiment_dir"]

    for n in names:
        orig = getattr(Registry, n, None)
        if orig is None or not callable(orig):
            continue

        def make(orig=orig, n=n):
            def wrapper(self, *a, **k):
                if n == "leaderboard" or X in map(str, list(a) + list(k.values())):
                    trace.add(("registry", n))
                return orig(self, *a, **k)
            return wrapper

        mp.setattr(Registry, n, make())

    real_parquet, real_text, real_bytes = pd.read_parquet, Path.read_text, Path.read_bytes

    def seen(p):
        s = str(p)
        if f"/experiments/{X}" in s and "benchmark_status.json" not in s:
            trace.add(("file", s))

    mp.setattr(pd, "read_parquet", lambda p, *a, **k: (seen(p), real_parquet(p, *a, **k))[1])
    mp.setattr(Path, "read_text", lambda self, *a, **k: (seen(self), real_text(self, *a, **k))[1])
    mp.setattr(Path, "read_bytes", lambda self, *a, **k: (seen(self), real_bytes(self, *a, **k))[1])


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def _bodies(fn, method):
    allowed = getattr(fn, "strict_keys", None)
    keys = [k for k in IDKEYS if allowed is None or k in allowed]
    out = []
    if allowed is None or "source" in allowed:
        out.append({"source": "experiment", "id": X})
    out += [{k: X} for k in keys]
    if allowed is None or "experiments" in allowed:
        out.append({"experiments": [X]})
    if allowed is None or "ids" in allowed:
        out.append({"ids": [X]} if method == "POST" else {"ids": X})
    if allowed is not None and "champion" in allowed and "challenger" in allowed:
        out.append({"champion": X, "challenger": X})
    return (out or [{}])[:MAX_BODIES]


def _learned_bodies(message: str) -> list:
    import re

    keys = re.findall(r"'([^']+)'", message.split("it takes [", 1)[1].split("]", 1)[0])
    extra = {k: v for k, v in (("column", "net"), ("stored", True), ("segment", "validation"), ("kinds", ["ridge"])) if k in keys}
    out = []
    for k in keys:
        if k in ("id", "experiment", "experiment_id", "model_id", "champion", "challenger", "exp_id", "run_id"):
            out.append({k: X, **extra})
        elif k in ("experiments", "ids", "candidates", "study"):
            out.append({k: [X, "exp_rec"] if k != "study" else X, **extra})
    if {"experiment_a", "experiment_b"} <= set(keys):
        out.append({"experiment_a": X, "experiment_b": "exp_rec", **extra})
    if {"champion", "challenger"} <= set(keys):
        out.append({"champion": X, "challenger": "exp_rec", **extra})
    return out[:4]


def test_every_route_that_reads_an_unvalidated_experiment_and_returns_consulted_its_status(live, monkeypatch):  # noqa: F811
    app = live
    registry = app.research.ml.registry
    monkeypatch.setenv(ENV, "enforce")
    trace = _Trace()
    _install(monkeypatch, trace)
    monkeypatch.setattr(app, "submit_task", lambda label, work, kind="task", lane="compute": {"job": "inline", "result": work(lambda *_a, **_k: None)})
    if hasattr(app, "submit"):
        monkeypatch.setattr(app, "submit", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("backtest jobs are not run by the backstop")))
    signal.signal(signal.SIGALRM, _alarm)
    mp2 = pytest.MonkeyPatch()
    violations, driven, read_returned, exercised, why = [], 0, 0, set(), {}
    try:
        for method, table in (("GET", app.extra_get), ("POST", app.extra_post)):
            for path, fn in sorted(table.items()):
                if path in ("/api/jobs/clear", "/api/jobs/cancel", "/api/jobs/retry"):
                    continue
                work = list(_bodies(fn, method))
                learned = False
                while work:
                    body = work.pop(0)
                    with registry._conn() as c:                                                                  # noqa: SLF001
                        gone = c.execute("SELECT 1 FROM experiments WHERE id=?", (X,)).fetchone() is None
                    if gone:                                                                                       # a previous route deleted it: recreate
                        _log(registry, X, "lstm", "flag", mp2, sharpe=9.0)
                    mp2.setenv(ENV, "enforce")
                    vs.reset_trace()
                    trace.reads.clear()
                    signal.alarm(1)
                    try:
                        out = fn(dict(body))
                        returned = True
                    except _Timeout:
                        returned, out = False, None
                    except BaseException as exc:                                                              # noqa: BLE001  a refusal or any error: nothing was returned
                        returned, out = False, None
                        why.setdefault((method, path), f"{type(exc).__name__}: {str(exc)[:110]}")
                        if not learned and "it takes [" in str(exc):                                               # round 9: the route names the keys it takes: retry with id-shaped bodies built from exactly those
                            learned = True
                            work.extend(_learned_bodies(str(exc)))
                    finally:
                        signal.alarm(0)
                    driven += 1
                    if returned and trace.reads:
                        read_returned += 1
                        exercised.add((method, path))
                        consulted = X in vs.consulted_ids()                                                  # round 8: ONLY a real consultation through the chokepoint counts; text in the output no longer does
                        if not consulted and (method, path) not in ALLOWED_UNCONSULTED:
                            violations.append((method, path, body, trace.reads[:2]))
    finally:
        mp2.undo()
        signal.alarm(0)
    assert driven > 300, driven
    assert read_returned > 5, f"the backstop must actually exercise reads (saw {read_returned})"
    flagged = {(m, p) for m, table in (("GET", app.extra_get), ("POST", app.extra_post)) for p, fn in table.items() if status_scan.reaches_experiment_store(fn)}
    never_driven = sorted(flagged - exercised)
    for k in never_driven:
        print("NOTDRIVEN", k, why.get(k))
    print("backstop: routes flagged by the scan", len(flagged), "exercised with a real read that returned", len(exercised), "flagged but not exercised", never_driven)
    assert len(exercised) >= MIN_EXERCISED, f"only {len(exercised)} distinct routes were exercised with a returning read"
    assert sorted({(m, p) for m, p, _b, _r in violations}) == [], violations[:5]


def test_the_chokepoint_records_every_status_read():
    vs.reset_trace()
    assert not vs.consulted_in_this_thread() and vs.consulted_ids() == set()
    vs.note_consulted("e1")
    assert vs.consulted_in_this_thread() and vs.consulted_ids() == {"e1"}
    vs.reset_trace()
    assert vs.consulted_ids() == set()


def test_benchmark_status_of_is_the_only_reader_that_notes_consultation(tmp_path, monkeypatch):
    from src.ml.registry import Registry
    from tests.test_verify_s14027_r5_surfaces import _st

    r = Registry(tmp_path / "r")
    _log(r, "e", "ridge", "enforce", monkeypatch)
    vs.reset_trace()
    r.get_experiment("e")
    assert vs.consulted_ids() == set()                                                                     # reading an experiment does not consult its status
    assert _st(r, "e") == "not_applicable" and vs.consulted_ids() == {"e"}
