"""INDEPENDENT verification (gate stage round 10): legitimate internal workflows under an activation record with the runtime audit hook installed. The scratch tree is the application root and lives under the user's home
(not /tmp, which the guard allows); the working directory is the tree. The controls are the workflows that work; the pins are the application's own default storage locations that the guard refuses. Synthetic content
only; no network; nothing is written to config/ of the repository. NOT written by the implementer."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

from src.dataplatform import audit_guard as AG, gate, gate_testing, registry
from tests.hook_attack_r10_run import build


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()


@pytest.fixture()
def enforcing():
    base = Path.home() / ".gate10_scratch"
    base.mkdir(exist_ok=True)
    root = build(base)
    AG.install()
    old = os.getcwd()
    os.chdir(root)
    with gate_testing.use_root(root):
        AG.refresh()
        assert gate.current_mode()["source"] == "activation_record"
        try:
            yield root
        finally:
            AG.refresh()
            os.chdir(old)
    AG.refresh()
    shutil.rmtree(root, ignore_errors=True)


def test_control_the_workflows_that_use_the_allowed_roots_work(enforcing):
    from src.marketdata.storage import MarketStore
    root = enforcing
    MarketStore(root)                                                                  # data/user/marketdata/marketdata.db (a new sqlite file in an allowed root)
    (root / "reports").mkdir(exist_ok=True); (root / "reports" / "r.json").write_text("{}")
    (root / "data/user").mkdir(exist_ok=True); (root / "data/user" / "jobs.json").write_text("{}")
    (root / "data/cache").mkdir(parents=True, exist_ok=True); (root / "data/cache" / "c.bin").write_bytes(b"x")
    with tempfile.NamedTemporaryFile() as f:
        f.write(b"x")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a").write_text("x")
    (root / "logs").mkdir(exist_ok=True); (root / "logs" / "l.txt").write_text("x")
    import pandas as pd
    pd.DataFrame({"a": [1]}).to_csv(root / "data/user" / "x.csv")
    assert AG.COUNTS["refused"] >= 0


@pytest.mark.xfail(strict=True, reason="R10-L1: the ML Lab registry (default root <root>/artifacts/ml, git-ignored; it holds experiments, trials, the prospective ledger and the benchmark status) is not an allowed write root: creating it under an activation record is refused (51 refusals in the 547-route sweep)")
def test_the_ml_lab_registry_can_be_created_under_enforcement(enforcing):
    from src.ml.registry import Registry
    Registry(enforcing / "artifacts" / "ml")


@pytest.mark.xfail(strict=True, reason="R10-L2: the benchmark gate's own append-only ledger (<root>/benchmarks/benchmark_gate.jsonl, src/benchmarks/policy.py) is not an allowed write root: recording a verdict under an activation record is refused")
def test_the_benchmark_gate_ledger_can_be_appended_under_enforcement(enforcing):
    from src.benchmarks import policy
    policy._append(enforcing, policy.FILE, {"verdict": "passed", "note": "synthetic"})
    assert (enforcing / "benchmarks" / policy.FILE).exists()
