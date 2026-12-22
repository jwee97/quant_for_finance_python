"""Independent verification (round 6): the benchmark-gate fields over real HTTP (raw JSON bytes: NaN, Infinity, a 400-digit integer, deep nesting): a refusal is a 400 with the way forward, never a 500, and no job starts."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from src.mllab import gate as bg
from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch

DS = '{"horizon": 42, "target": "fwd_ret_42"}'
MODEL = '{"kind": "lstm", "params": {}}'


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("bgate6h_root"), config)
    bundle = make_bundle(n_assets=8, n=1300, seed=3, alpha=1.0)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("bgate6h_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    app.jobs = []
    app.submit_task = lambda label, work, kind="task", lane="compute": app.jobs.append(label) or {"job": "stub", "label": label}
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def _raw(running, path, raw: bytes):
    req = urllib.request.Request(running.url.rstrip("/") + path, data=raw, headers={"Content-Type": "application/json", "X-Token": running.token}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


LITERALS = ["NaN", "Infinity", "-Infinity", "9" * 400, "1e999", "true", "false", "null", "0", '""', '"flag "', '"FLAG"', "[]", "{}", '["flag"]', '{"a": ' * 50 + "1" + "}" * 50, '"' + "9" * 400 + '"', '"\\u0000"']
PATHS = ["/api/ml/train", "/api/ml/tune", "/api/ml/search", "/api/ml/compare-strategies", "/api/ml/simulate", "/api/ml/features/study", "/api/ml/dataset/build", "/api/ml/null-controls/run", "/api/ml/multiseed/run"]


@pytest.mark.parametrize("path", PATHS)
def test_garbage_benchmark_gate_over_http_is_a_400_never_a_500_and_starts_no_job(live, path):
    running, app = live
    before = len(app.jobs)
    for lit in LITERALS:
        raw = ('{"model": %s, "dataset": %s, "kinds": ["lstm"], "models": [%s], "id": "x", "benchmark_gate": %s}' % (MODEL, DS, MODEL, lit)).encode()
        code, body = _raw(running, path, raw)
        assert code == 400, (path, lit[:40], code, body[:200])
    assert len(app.jobs) == before


def test_a_refusal_over_http_carries_the_way_forward_and_is_logged(live):
    running, app = live
    code, body = _raw(running, "/api/ml/train", ('{"model": %s, "dataset": %s}' % (MODEL, DS)).encode())
    assert code == 400 and "benchmark ladder" in body and "Linear versus nonlinear benchmarks" in body
    assert any(e["status"] == "refused" for e in bg.read_events(app.root))


def test_the_status_route_over_http(live):
    running, app = live
    with urllib.request.urlopen(urllib.request.Request(running.url.rstrip("/") + "/api/ml/benchmark-gate", headers={"X-Token": running.token}), timeout=30) as r:
        st = json.loads(r.read())
    assert st["default"] == "enforce" and st["mode"] == "enforce" and "not a security boundary" in st["policy"]
