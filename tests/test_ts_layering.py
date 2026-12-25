"""Wave 4 layering: forecast holds no import of validation/benchmarks; the injected evidence identity equals the local default."""
import ast
import pathlib

import numpy as np

from src.benchmarks import policy as bp
from src.forecast import evaluate as ev
from src.forecast.base import History
from src.forecast.registry import METHODS
from src.research import ts_forecast as tf

ROOT = pathlib.Path(__file__).resolve().parents[1] / "src" / "forecast"


def test_forecast_package_has_no_validation_or_benchmarks_import():
    bad = []
    for f in [ROOT / n for n in ("evaluate.py", "protocol.py", "causality.py", "ts_baselines.py")]:       # scoring.py's edge to validation predates Wave 4 and is in the recorded baseline
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            mods = [n.module or ""] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names] if isinstance(n, ast.Import) else []
            bad += [f"{f.name}:{m}" for m in mods if any(t in m.split(".") for t in ("validation", "benchmarks"))]
    assert bad == []


def test_local_identity_equals_policy_hashes():
    a = np.random.default_rng(0).normal(size=(7, 3))
    loc = ev._LocalEvidence
    assert loc.array_hash(a, a[:2]) == bp.array_hash(a, a[:2])
    spec = {"k": [1, 2.5, "x"], "a": {"z": 1}}
    assert loc.identity_hash(spec) == bp.identity_hash(spec) and loc.UNVALIDATED == bp.UNVALIDATED


def test_injected_and_default_runs_share_identity():
    r = np.random.default_rng(1).normal(0, 0.01, 700)
    h = History(100 * np.exp(np.cumsum(r)), __import__("pandas").bdate_range("2020-01-01", periods=700))
    kw = dict(horizon=5, n_origins=30, n_paths=100, tier="exploratory", seed=3)
    a = tf.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"]}, **kw)
    b = ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"]}, **kw)
    assert a["identity"]["hash"] == b["identity"]["hash"] and a["status"]["validation_status"] == b["status"]["validation_status"]
