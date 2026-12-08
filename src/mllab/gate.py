"""The benchmark gate for complex neural architectures (MASTER_SPEC 14: "require meaningful benchmarks before complex neural architectures").

A deep model (``ml.param_schema.DEEP_KINDS``) is trained through ``training_api.prepare``. Before it starts, that path asks :func:`check`: has a benchmark LADDER (:func:`mllab.ablate.benchmark_ladder`) been run
on the platform's data at the same label horizon, with at least two models of which one is a naive or linear baseline? The ladder runs of the ML lab (source ``platform``) are recorded here (an append-only
JSON-lines file under the app's data root), so the answer does not depend on anybody's memory.

Modes (``benchmark_gate`` in the training request, or the ``QUANT_BENCHMARK_GATE`` environment variable for a default; the request wins):

* ``flag`` (default, for backward compatibility with every existing training workflow): training proceeds, and the gate's status (``satisfied`` or ``missing``) is written into the run's saved request and
  returned with the run, so a model trained without a benchmark is visibly marked as such;
* ``enforce``: a missing ladder REFUSES the training with the way forward (run the ladder first);
* ``off``: allowed only with ``benchmark_override`` (a non-empty reason), which is recorded with the run.

What the gate does not do: it does not require the neural network to beat the baselines (the ladder reports whether a model earns its complexity; whether to deploy it is a decision), and the ladder's panel is
the lab's own price features, not the training request's feature set: the identity checked is the platform data and the horizon. Protected test and forward segments are never read by the ladder."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

MODES = ("flag", "enforce", "off")
BASELINES = ("naive", "ridge", "lasso", "enet")
FILE = "ladders.jsonl"


def _path(root) -> Path:
    return Path(root) / "mllab" / FILE


def record_ladder(root, horizon: int, models, best: str, earned, request_hash: str | None = None, source: str = "platform") -> dict:
    """Append one ladder run to the record (platform data only: a ladder on a simulated panel says nothing about the platform's data)."""
    rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "source": source, "horizon": int(horizon), "models": list(models), "best": best, "earned_complexity": list(earned), "request_hash": request_hash}
    p = _path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def find(root, horizon: int) -> dict | None:
    """The latest recorded platform ladder at ``horizon`` with at least two models, one of them a naive or linear baseline."""
    p = _path(root)
    if not p.exists():
        return None
    best = None
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("source") == "platform" and r.get("horizon") == int(horizon) and len(r.get("models", [])) >= 2 and any(m in BASELINES for m in r["models"]):
            best = r
    return best


def mode_from(body: dict | None) -> tuple[str, str | None]:
    body = body or {}
    mode = body.get("benchmark_gate", os.environ.get("QUANT_BENCHMARK_GATE", "flag"))
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"benchmark_gate must be one of {list(MODES)}")
    override = body.get("benchmark_override")
    if override is not None and (not isinstance(override, str) or not override.strip()):
        raise ValueError("benchmark_override must be a non-empty reason (it is recorded with the run)")
    return mode, (override.strip() if override else None)


def check(root, horizon: int, kind: str, body: dict | None = None) -> dict:
    """The gate for training a ``kind`` network at ``horizon``. Returns the record to store with the run; raises ``ValueError`` (with the way forward) when mode ``enforce`` finds no ladder, or mode ``off`` has no reason."""
    mode, override = mode_from(body)
    rec = find(root, horizon)
    out = {"mode": mode, "kind": kind, "horizon": int(horizon), "status": "satisfied" if rec else "missing", "ladder": rec, "override": override}
    if mode == "off":
        if not override:
            raise ValueError("benchmark_gate 'off' needs benchmark_override: a reason for training a neural network without a benchmark ladder (it is recorded with the run)")
        out["status"] = "overridden" if not rec else "satisfied"
    elif not rec:
        way = (f"run the benchmark ladder on the platform data at horizon {int(horizon)} first (ML Lab, 'Linear versus nonlinear benchmarks', source platform, at least a naive or ridge model and one more), "
               "or pass benchmark_override with a reason")
        if mode == "enforce":
            raise ValueError(f"no benchmark ladder exists for the platform data at horizon {int(horizon)}: {way}")
        out["warning"] = f"FLAGGED: this {kind} network is trained without a benchmark ladder at horizon {int(horizon)} ({way})"
    return out
