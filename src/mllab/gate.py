"""The benchmark gate for complex neural architectures (MASTER_SPEC 14: "require meaningful benchmarks before complex neural architectures").

A neural model (:func:`neural_kinds`: the deep sequence models, the autoencoders and the graph networks gcn / gat) is built through a few choke points, each of which asks :func:`check` or :func:`guard`: the experiment-configuration
step of the ML API (``MLApi._overrides``: train, tune, search, features study, model comparison, optimisation, null controls, plan candidates all pass through it), ``training_api.prepare`` (also when ``checkpointing`` is false)
and ``ml.experiments.run_experiment`` (every library caller; there only the operator's environment floor applies, because the request is not visible). The question: has a benchmark LADDER (:func:`mllab.ablate.benchmark_ladder`) been run
on the platform's data at the same label horizon, with at least two models of which one is a naive or linear baseline? The ladder runs of the ML lab (source ``platform``) are recorded here (an append-only
JSON-lines file under the app's data root), so the answer does not depend on anybody's memory.

Modes. The DEFAULT is ``enforce`` (the owner's decision, MASTER_SPEC 14 makes the benchmark REQUIRED). The ``QUANT_BENCHMARK_GATE`` environment variable, when set explicitly to ``enforce``, is the operator's FLOOR: a request cannot lower it
(``benchmark_gate: "flag"`` or ``"off"`` in a request is then refused). Set to ``flag`` it is the operator's explicit opt-in to warn-only. Unset, the default is ``enforce`` and a request may opt DOWN explicitly:

* ``enforce`` (the default): a missing ladder REFUSES the training with the way forward (run the ladder first);
* ``flag`` (explicit opt-in only: ``benchmark_gate: "flag"`` in a request, ``--benchmark-gate flag`` on the CLI or ``QUANT_BENCHMARK_GATE=flag``): training proceeds, and the gate's status (``satisfied`` or ``missing``) is written into the run's saved request and
  returned with the run with a FLAGGED warning, so a model trained without a benchmark is visibly marked as such;
* ``off`` (explicit, loud): allowed only when the environment is not ``enforce`` and with ``benchmark_override`` (a non-empty reason), which is recorded with the run; the status is ``overridden`` and a warning says the benchmark was waived.

Every neural build through the ML API is also appended to ``mllab/gate_events.jsonl`` (time, mode, status, kind, horizon, override), so a flagged or overridden build leaves a record on every route, not only in a training run's saved request.

POLICY, stated plainly: the specification says benchmarks are REQUIRED before complex neural architectures and the owner approved enforcement: the default is ``enforce``. The gate is a POLICY / INTEGRITY control, not a security boundary: it checks that a ladder RECORD exists (platform source, same horizon, at least two models one of them naive or linear)
in a file under the app root that anyone with write access to the root can edit; it does not check that the ladder was run on the data or features the network uses, nor that the network beat the baselines.

WHAT THE GATE COVERS, plainly: the ML EXPERIMENT PATH only (the ML API routes, ``training_api.prepare``, ``ml.experiments.run_experiment`` and the model factory ``ml.models.make_model``, which the CLI, saved-experiment re-runs, multiseed, retraining, simulation and frozen evaluation all use). Neural training elsewhere in the repository is NOT behind
the gate: the backtest's ``deep_window`` model, the distributional neural networks, the network (graph) similarity GNN, deep hedging in the options lab, the mathlib neural SDE; each is a separate research tool outside the ML experiment path. The CLI and library callers find the ladder record through
:func:`app_root` (the web app's root when it configured one, else ``QUANT_APP_ROOT``, else the repository root, the web app's own default).

What the gate does not do: it does not require the neural network to beat the baselines (the ladder reports whether a model earns its complexity; whether to deploy it is a decision), and the ladder's panel is
the lab's own price features, not the training request's feature set: the identity checked is the platform data and the horizon. Protected test and forward segments are never read by the ladder."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from pathlib import Path

MODES = ("flag", "enforce", "off")
ENV_MODES = ("flag", "enforce")
DEFAULT_MODE = "enforce"
ROOT = None                                                                          # the app's data root, set once by the lab's API (configure); the library choke point reads the ladder record there


def configure(root) -> None:
    global ROOT
    ROOT = Path(root)


def app_root() -> Path:
    """Where the ladder record lives: the root the web app was configured with, else ``QUANT_APP_ROOT``, else the repository root (the web app's own default root), so the CLI and library callers find the same record the web app writes."""
    if ROOT is not None:
        return ROOT
    env = os.environ.get("QUANT_APP_ROOT")
    if env:
        return Path(env)
    from ..utils.config import project_root

    return project_root()


def neural_kinds() -> set:
    """Every model kind the gate covers: the deep sequence models and autoencoders of the training path and the graph networks."""
    from ..ml import gates
    from ..ml.param_schema import DEEP_KINDS

    return set(DEEP_KINDS) | set(gates.DEEP_KINDS) | set(gates.RL_KINDS)                 # the networks, the graph networks and the reinforcement-learning agents (ppo, sac, recurrent_ppo) of the ML experiment path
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
    """The operator's mode: ``QUANT_BENCHMARK_GATE`` (``flag`` or ``enforce``), ``enforce`` when unset."""
    env = os.environ.get("QUANT_BENCHMARK_GATE", DEFAULT_MODE)
    if env not in ENV_MODES:
        raise ValueError(f"QUANT_BENCHMARK_GATE must be one of {list(ENV_MODES)}, got {env!r}")
    return env


def env_is_floor() -> bool:
    """True when the operator SET ``QUANT_BENCHMARK_GATE=enforce`` explicitly: then no request can lower the mode. Unset, ``enforce`` is only the default and a request may opt down explicitly."""
    return os.environ.get("QUANT_BENCHMARK_GATE") == "enforce"


def mode_from(body: dict | None) -> tuple[str, str | None]:
    """The effective mode and override reason of a request. The environment is a floor the request cannot lower; the request may raise it."""
    body = body or {}
    env = env_mode()
    mode = body.get("benchmark_gate", env)
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"benchmark_gate must be one of {list(MODES)}")
    if env_is_floor() and mode != "enforce":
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
        if not rec:
            out["warning"] = f"BENCHMARK WAIVED (benchmark_gate off): this {kind} network is trained without a benchmark ladder at horizon {int(horizon)}; reason: {override}"
    elif not rec:
        way = (f"run the benchmark ladder on the platform data at horizon {int(horizon)} first (ML Lab, 'Linear versus nonlinear benchmarks', source platform, at least a naive or ridge model and one more), "
               "or opt out explicitly: benchmark_gate 'flag', or 'off' with benchmark_override (a reason)")
        if mode == "enforce":
            raise ValueError(f"no benchmark ladder exists for the platform data at horizon {int(horizon)}: {way}")
        out["warning"] = f"FLAGGED: this {kind} network is trained without a benchmark ladder at horizon {int(horizon)} ({way})"
    return out


def log_event(root, record: dict, route: str = "", reason: str | None = None) -> None:
    """Append the gate's record for one neural build to ``mllab/gate_events.jsonl`` (flagged, satisfied, overridden or REFUSED, with the reason of a refusal)."""
    p = Path(root) / "mllab" / "gate_events.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "route": route, **{k: record.get(k) for k in ("mode", "status", "kind", "horizon", "override")}}
    if reason:
        row["reason"] = reason
    with p.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def _refusal(horizon) -> str:
    where = f"at horizon {horizon}" if horizon is not None else "(at any horizon)"
    way = "run the ML Lab's 'Linear versus nonlinear benchmarks' (source platform) first"
    if env_is_floor():
        return f"the operator requires a benchmark ladder before a neural network (QUANT_BENCHMARK_GATE=enforce) and none exists for the platform data {where}: {way}"
    return (f"a benchmark ladder is required before a neural network (the default policy, MASTER_SPEC 14) and none exists for the platform data {where}: {way}, "
            "or opt out explicitly (benchmark_gate 'flag', or 'off' with benchmark_override; CLI --benchmark-gate; QUANT_BENCHMARK_GATE=flag)")


def scope_mode() -> str:
    """The mode the library choke points apply: the request scope's (``collect`` / ``scope``: validated at the API against the operator's floor) when it names one, else the environment's (``enforce`` by default)."""
    req = getattr(_TL, "request", None) or {}
    if "benchmark_gate" in req:
        return mode_from(req)[0]
    return env_mode()


def read_events(root, limit: int = 50) -> list:
    """The last ``limit`` rows of ``mllab/gate_events.jsonl`` (newest last)."""
    p = Path(root) / "mllab" / "gate_events.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows[-int(limit):]


def status(root) -> dict:
    """What the gate says about itself (``GET /api/ml/benchmark-gate``): the mode in force and why, the recorded platform ladders, the counts of every status in the event log (refusals included) and the latest events."""
    env = os.environ.get("QUANT_BENCHMARK_GATE")
    try:
        mode, problem = env_mode(), None
    except ValueError as exc:
        mode, problem = None, str(exc)
    p = _path(root)
    ladders = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("source") == "platform":
                ladders.append({k: r.get(k) for k in ("at", "horizon", "models", "best")})
    events = read_events(root, 10000)
    counts: dict = {}
    for e in events:
        counts[e.get("status")] = counts.get(e.get("status"), 0) + 1
    return {"mode": mode, "environment": env, "environment_problem": problem, "default": DEFAULT_MODE, "operator_floor": env_is_floor(), "modes": list(MODES),
            "ladder_horizons": sorted({int(r["horizon"]) for r in ladders if r.get("horizon") is not None}), "ladders": ladders[-20:], "event_counts": counts, "events": events[-50:],
            "policy": "A neural network needs a recorded benchmark ladder (platform data, same horizon, at least two models one of them naive or linear). Default enforce; 'flag' (warn and record) and 'off' (needs a reason) are explicit opt-ins "
                      "that no operator floor (QUANT_BENCHMARK_GATE=enforce) allows. A policy and integrity control, not a security boundary: it checks that a ladder record exists, not that the network beat it.",
            "covers": "the ML experiment path: /api/ml/* routes, training_api.prepare, ml.experiments.run_experiment, ml.models.make_model (CLI, re-runs). Not: backtest deep_window, distributional networks, network GNN, deep hedging, mathlib neural SDE."}


def guard(cfg: dict) -> None:
    """The library choke point (``ml.experiments.run_experiment``): with the default ``enforce`` (or an explicit one) a neural model is refused unless a platform ladder exists at its horizon; a request that opted down at the ML API
    (its scope is carried into the job) or ``QUANT_BENCHMARK_GATE=flag`` skips it (the API already recorded the flag). Raises ``ValueError``."""
    kinds = neural_in(model_kinds(cfg.get("model")))
    if not kinds:
        return
    mode = scope_mode()
    if mode != "enforce":
        return
    horizon = int((cfg.get("dataset") or {}).get("horizon") or 21)
    ladder = find(app_root(), horizon)
    if ladder is None:
        log_event(app_root(), {"mode": "enforce", "status": "refused", "kind": "+".join(kinds), "horizon": horizon}, "ml.experiments.run_experiment", "no benchmark ladder")
        raise ValueError(_refusal(horizon))


# ------------------------------------------------------------------------------------------------------------------ what a request builds
KEYS = ("benchmark_gate", "benchmark_override")
_TL = threading.local()


def _member_kinds(text: str) -> set:
    """The kinds of a member list in the platform's grammar ``kind[setting=value;setting=value],kind``: the bracketed settings are dropped before the list is split (their values may contain commas), so ``lstm[epochs=1]`` is ``lstm``."""
    import re

    plain = re.sub(r"\[[^\]]*\]?", "", str(text))                                         # also an unterminated bracket: everything after it belongs to the member's settings
    return {t.strip().split(":")[0].strip() for t in plain.split(",") if t.strip()}


def model_kinds(model) -> set:
    """Every model kind a model spec builds: its own kind, the members of an ensemble (``params.members``, a comma-separated string or a list), and any model nested in its settings (a dict with a ``kind``, or a list
    of them, or a ``base`` / ``base_model`` kind), to any depth."""
    out: set = set()

    def walk(x, depth=0):
        if depth > 6:
            return
        if isinstance(x, dict):
            k = x.get("kind")
            if isinstance(k, str):
                out.add(k.strip())
            for key, v in x.items():
                if key in ("members", "base", "base_model", "kinds", "models") and isinstance(v, str):
                    out.update(_member_kinds(v))
                elif key in ("members", "kinds", "models", "base_models") and isinstance(v, (list, tuple)):
                    for t in v:
                        if isinstance(t, str):
                            out.update(_member_kinds(t))
                    for t in v:
                        walk(t, depth + 1)
                elif isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            for t in x:
                walk(t, depth + 1)

    walk(model)
    return out


def neural_in(kinds) -> list:
    return sorted(set(kinds) & neural_kinds())


def body_kinds(body) -> list:
    """Neural kinds named anywhere in a request body (a ``model`` or ``models`` entry, ensemble members, a ``kinds`` list of a search)."""
    return neural_in(model_kinds(body)) if isinstance(body, dict) else []


def body_horizon(body: dict) -> int:
    ds = body.get("dataset") if isinstance(body.get("dataset"), dict) else {}
    h = ds.get("horizon")
    if isinstance(h, int) and not isinstance(h, bool) and h > 0:
        return h
    import re

    m = re.search(r"_(\d+)$", str(ds.get("target") or ""))
    return int(m.group(1)) if m else 21


@contextlib.contextmanager
def collect(body=None):
    """Scope of one API request: the request-level gate settings (``benchmark_gate``, ``benchmark_override``) of its top-level body apply to every experiment-building step inside it (sub-bodies of a comparison,
    a search, candidates), and every gate record made inside is gathered for the response."""
    prev = (getattr(_TL, "recs", None), getattr(_TL, "request", None))
    _TL.recs = []
    _TL.request = {k: body[k] for k in KEYS if isinstance(body, dict) and k in body}
    try:
        yield _TL.recs
    finally:
        _TL.recs, _TL.request = prev


def capture() -> dict:
    """The request-level gate settings of the current scope, to carry into a job's worker thread (``scope``)."""
    return dict(getattr(_TL, "request", None) or {})


@contextlib.contextmanager
def scope(request: dict | None):
    """Re-enter a captured request scope in another thread (a job started by an API route), so the library choke points apply the mode the API approved."""
    prev = getattr(_TL, "request", None)
    _TL.request = dict(request or {})
    try:
        yield
    finally:
        _TL.request = prev


def validate_request(body) -> None:
    """Refuse a malformed ``benchmark_gate`` / ``benchmark_override`` on ANY route, whether or not the request names a neural model (a garbage value is an error, never silently ignored). Raises ``ValueError``."""
    if isinstance(body, dict) and any(k in body for k in KEYS):
        mode_from(body)


def enforce(root, horizon: int, kinds, body, route: str = "") -> dict | None:
    """The gate for building the neural ``kinds`` of one request step at ``horizon``. Applies the mode of the request (merged with the request-level settings of the enclosing scope), logs the build in
    ``gate_events.jsonl`` (a REFUSAL too, with its reason), gathers the record for the response and returns it. Raises ``ValueError`` when the gate refuses. Returns ``None`` when no kind is neural."""
    kinds = neural_in(kinds)
    if not kinds:
        return None
    own = {k: body[k] for k in KEYS if isinstance(body, dict) and k in body}
    req = {**(getattr(_TL, "request", None) or {}), **own}
    label = "+".join(kinds)
    try:
        rec = check(root, horizon, label, req)
    except ValueError as exc:
        log_event(root, {"mode": req.get("benchmark_gate", os.environ.get("QUANT_BENCHMARK_GATE", DEFAULT_MODE)), "status": "refused", "kind": label, "horizon": horizon, "override": req.get("benchmark_override")}, route, str(exc))
        raise
    log_event(root, rec, route)
    recs = getattr(_TL, "recs", None)
    if recs is not None:
        item = {k: rec[k] for k in ("mode", "status", "kind", "horizon", "override", "warning") if k in rec}
        if item not in recs:
            recs.append(item)
    return rec


def summarise(recs: list) -> dict | None:
    """The one gate status a response carries for the builds of its request: the record itself when there is one, else the worst status with every build listed."""
    if not recs:
        return None
    if len(recs) == 1:
        return recs[0]
    order = {"missing": 0, "overridden": 1, "satisfied": 2}
    return {"status": min((r["status"] for r in recs), key=lambda s: order.get(s, 0)), "builds": recs, "warning": next((r["warning"] for r in recs if r.get("warning")), None)}


def find_any(root) -> dict | None:
    """The latest recorded platform ladder at ANY horizon with at least two models, one of them a baseline."""
    p = _path(root)
    if not p.exists():
        return None
    best = None
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("source") == "platform" and len(r.get("models", [])) >= 2 and any(m in BASELINES for m in r["models"]):
            best = r
    return best


def guard_model(kind: str, params: dict | None = None) -> None:
    """The factory-level backstop (``ml.models.make_model``, which every path uses: experiments, saved-experiment re-runs, multiseed, retraining, simulation, frozen evaluation, the CLI). Under the default ``enforce`` a neural model, or an
    ensemble with a neural member, is not built unless a platform ladder exists (at ANY horizon here: the factory does not know the horizon; the horizon-specific checks are at the API and in ``run_experiment``). Raises ``ValueError``;
    under an explicit ``flag`` / ``off`` scope it does nothing."""
    if scope_mode() != "enforce":
        return
    kinds = neural_in(model_kinds({"kind": kind, "params": params or {}}))
    if not kinds:
        return
    if find_any(app_root()) is None:
        log_event(app_root(), {"mode": "enforce", "status": "refused", "kind": "+".join(kinds), "horizon": None}, "ml.models.make_model", "no benchmark ladder")
        raise ValueError(_refusal(None))
