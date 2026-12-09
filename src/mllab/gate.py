"""The benchmark gate for complex neural architectures (MASTER_SPEC 14: "require meaningful benchmarks before complex neural architectures").

A neural model (:func:`neural_kinds`: the deep sequence models, the autoencoders and the graph networks gcn / gat) is built through a few choke points, each of which asks :func:`check` or :func:`guard`: the experiment-configuration
step of the ML API (``MLApi._overrides``: train, tune, search, features study, model comparison, optimisation, null controls, plan candidates all pass through it), ``training_api.prepare`` (also when ``checkpointing`` is false)
and ``ml.experiments.run_experiment`` (every library caller; there only the operator's environment floor applies, because the request is not visible). The question: has a benchmark LADDER (:func:`mllab.ablate.benchmark_ladder`) been run
on the platform's data at the same label horizon, with at least two models of which one is a naive or linear baseline? The ladder runs of the ML lab (source ``platform``) are recorded here (an append-only
JSON-lines file under the app's data root), so the answer does not depend on anybody's memory.

Modes. The ``QUANT_BENCHMARK_GATE`` environment variable (``flag`` by default, or ``enforce``) is the operator's FLOOR: a request cannot lower it (an operator who sets ``enforce`` makes the benchmark required; ``benchmark_gate: "flag"`` or ``"off"`` in a request is then
refused). Without it the request chooses, and may only raise (``enforce``) or, with a recorded reason, lower (``off``):

* ``flag`` (default, for backward compatibility with every existing training workflow): training proceeds, and the gate's status (``satisfied`` or ``missing``) is written into the run's saved request and
  returned with the run, so a model trained without a benchmark is visibly marked as such;
* ``enforce``: a missing ladder REFUSES the training with the way forward (run the ladder first);
* ``off``: allowed only when the environment is not ``enforce`` and with ``benchmark_override`` (a non-empty reason), which is recorded with the run.

Every neural build through the ML API is also appended to ``mllab/gate_events.jsonl`` (time, mode, status, kind, horizon, override), so a flagged or overridden build leaves a record on every route, not only in a training run's saved request.

POLICY, stated plainly: the specification says benchmarks are REQUIRED before complex neural architectures. With the default mode ``flag`` that requirement is a recorded WARNING, not a refusal, unless the operator sets ``QUANT_BENCHMARK_GATE=enforce``. The default was kept at ``flag`` because about 30 existing test files and workflows train deep models without a ladder; whether to make the requirement binding is the owner's decision.

What the gate does not do: it does not require the neural network to beat the baselines (the ladder reports whether a model earns its complexity; whether to deploy it is a decision), and the ladder's panel is
the lab's own price features, not the training request's feature set: the identity checked is the platform data and the horizon. Protected test and forward segments are never read by the ladder."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

MODES = ("flag", "enforce", "off")
ENV_MODES = ("flag", "enforce")
ROOT = None                                                                          # the app's data root, set once by the lab's API (configure); the library choke point reads the ladder record there


def configure(root) -> None:
    global ROOT
    ROOT = Path(root)


def neural_kinds() -> set:
    """Every model kind the gate covers: the deep sequence models and autoencoders of the training path and the graph networks."""
    from ..ml import gates
    from ..ml.param_schema import DEEP_KINDS

    return set(DEEP_KINDS) | set(gates.DEEP_KINDS)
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


def env_mode() -> str:
    env = os.environ.get("QUANT_BENCHMARK_GATE", "flag")
    if env not in ENV_MODES:
        raise ValueError(f"QUANT_BENCHMARK_GATE must be one of {list(ENV_MODES)}, got {env!r}")
    return env


def mode_from(body: dict | None) -> tuple[str, str | None]:
    """The effective mode and override reason of a request. The environment is a floor the request cannot lower; the request may raise it."""
    body = body or {}
    env = env_mode()
    mode = body.get("benchmark_gate", env)
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"benchmark_gate must be one of {list(MODES)}")
    if env == "enforce" and mode != "enforce":
        raise ValueError("the operator requires a benchmark ladder before a neural network (QUANT_BENCHMARK_GATE=enforce): a request cannot lower that")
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


def log_event(root, record: dict, route: str = "") -> None:
    """Append the gate's record for one neural build to ``mllab/gate_events.jsonl`` (flagged, satisfied, overridden or refused)."""
    p = Path(root) / "mllab" / "gate_events.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "route": route, **{k: record.get(k) for k in ("mode", "status", "kind", "horizon", "override")}}
    with p.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def guard(cfg: dict) -> None:
    """The library choke point (``ml.experiments.run_experiment``): the operator's floor only. With ``QUANT_BENCHMARK_GATE=enforce`` a neural model is refused unless a platform ladder exists at its horizon; the request-level
    modes are applied earlier, at the ML API. Raises ``ValueError``."""
    kind = (cfg.get("model") or {}).get("kind")
    if kind not in neural_kinds() or env_mode() != "enforce":
        return
    horizon = int((cfg.get("dataset") or {}).get("horizon") or 21)
    ladder = find(ROOT, horizon) if ROOT is not None else None
    if ladder is None:
        raise ValueError(f"the operator requires a benchmark ladder before a neural network (QUANT_BENCHMARK_GATE=enforce) and none exists for the platform data at horizon {horizon}: run the ML Lab's 'Linear versus nonlinear benchmarks' (source platform) first")
