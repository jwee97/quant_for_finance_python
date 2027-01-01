"""The benchmark gate for complex neural architectures (MASTER_SPEC 14: "require meaningful benchmarks before complex neural architectures").

A neural model (:func:`neural_kinds`: the deep sequence models, the autoencoders and the graph networks gcn / gat) is built through a few choke points, each of which asks :func:`check` or :func:`guard`: the experiment-configuration
step of the ML API (``MLApi._overrides``: train, tune, search, features study, model comparison, optimisation, null controls, plan candidates all pass through it), ``training_api.prepare`` (also when ``checkpointing`` is false)
and ``ml.experiments.run_experiment`` (every library caller; there only the operator's environment floor applies, because the request is not visible). The question: has a benchmark LADDER (:func:`mllab.ablate.benchmark_ladder`) been run
on the data the network trains on (:func:`mismatches`: same horizon and forward-return target, the request's universe a subset of the ladder's, dates inside its window, identical price history), with distinct models including naive and a linear baseline? A record without a dataset identity (legacy) does not count. The ladder runs of the ML lab (source ``platform``) are recorded here (an append-only
JSON-lines file under the app's data root), so the answer does not depend on anybody's memory.

Modes. The DEFAULT is ``enforce`` (the owner's decision, MASTER_SPEC 14 makes the benchmark REQUIRED). The ``QUANT_BENCHMARK_GATE`` environment variable, when set explicitly to ``enforce``, is the operator's FLOOR: a request cannot lower it
(``benchmark_gate: "flag"`` or ``"off"`` in a request is then refused). Set to ``flag`` it is the operator's explicit opt-in to warn-only. Unset, the default is ``enforce`` and a request may opt DOWN explicitly:

* ``enforce`` (the default): a missing ladder REFUSES the training with the way forward (run the ladder first);
* ``flag`` (explicit opt-in only: ``benchmark_gate: "flag"`` in a request, ``--benchmark-gate flag`` on the CLI or ``QUANT_BENCHMARK_GATE=flag``): training proceeds, and the gate's status (``satisfied`` or ``missing``) is written into the run's saved request and
  returned with the run with a FLAGGED warning, so a model trained without a benchmark is visibly marked as such;
* ``off`` (explicit, loud): allowed only when the environment is not ``enforce`` and with ``benchmark_override`` (a non-empty reason), which is recorded with the run; the status is ``overridden`` and a warning says the benchmark was waived.

Every neural build through the ML API is also appended to ``mllab/gate_events.jsonl`` (time, mode, status, kind, horizon, override), so a flagged or overridden build leaves a record on every route, not only in a training run's saved request.

POLICY, stated plainly: the specification says benchmarks are REQUIRED before complex neural architectures and the owner approved enforcement: the default is ``enforce``. The gate is a POLICY / INTEGRITY control, not a security boundary: it checks that a ladder RECORD exists (platform source, same horizon, at least two models one of them naive or linear)
in a file under the app root that anybody with write access to the root can edit; it does not check that the ladder used the network's feature set, nor that the network beat the baselines.

WHAT THE GATE COVERS, plainly: the ML EXPERIMENT PATH and the backtest's ``deep_window`` / ``deep_representation`` forecasters, the Chronos / TimesFM forecasters and ``ml_factor_model`` kind ``mlp`` (``guard_data``, same ladder rule on the backtest's prices; the last two with the models their policy requires in the ladder): the ML API routes, ``training_api.prepare``,
``ml.experiments.run_experiment`` and the model factory ``ml.models.make_model``, which the CLI, saved-experiment re-runs, multiseed, retraining, simulation and frozen evaluation all use. The OTHER research-facing neural architectures (distributional MDN / ProbabilisticNN, the Scenarios generators ``wgan_gp``, ``factor_vae`` and ``diffusion``, the network GNN,
deep hedging, the mathlib neural SDE on your own series, PINN, graph forecasting, deep RL) are covered by TASK-SPECIFIC policies in :mod:`benchmarks.policy` (owner decision 1, Dec 22; ``GET /api/ml/benchmark-policies``): the forward-return ladder is not their benchmark. Four tiers: library execution (no certificate), an explicit
``research_mode: "exploratory"`` (output ``unvalidated``, never promotion-eligible), the default formal run (the policy's baselines run inline on one partition) and promotion (fail closed). A policy whose runner is not implemented is exploratory-only and listed as such. The CLI and library callers find the ladder record through
:func:`app_root` (the web app's root when it configured one, else ``QUANT_APP_ROOT``, else the repository root, the web app's own default).

TARGET FAMILIES (owner decision 2): a ladder is measured on ONE label family (``excess_ret``, or ``rank``, ``riskadj``, ``resid_ret``, ``sector_ret``: :mod:`mllab.targets_eval`) and unlocks only a request on the SAME family (a rank ladder does not unlock a riskadj network); a ``sector_ret`` ladder
additionally binds the group map, and its classification is static (not point in time), recorded as such.

What the gate does not do: it does not require the neural network to beat the baselines (the ladder reports whether a model earns its complexity; whether to deploy it is a decision), and the ladder's panel is
the lab's own price features, not the training request's feature set: the identity checked is the platform data (universe, window, price history), the label and the horizon. Protected test and forward segments are never read by the ladder."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import threading
import time
import warnings
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)
_WARNED: set = set()                                                                 # (file, line number, line) already warned about: a damaged line is reported once, not on every read
MODES = ("flag", "enforce", "off")
ENV_MODES = ("flag", "enforce")
DEFAULT_MODE = "enforce"
UNVALIDATED, BENCHMARK_RECORDED = "unvalidated", "benchmark_recorded"                    # validation_status of a build: no ladder for its data (explicit opt-down) / a ladder exists (the network itself was not compared with it: never 'validated')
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
LINEAR = ("ridge", "lasso", "enet")
FILE = "ladders.jsonl"
MAX_OVERRIDE = 500                                                                   # characters of a benchmark_override reason (it is stored with the run and in the event log)
IDENTITY_VERSION = 1
DERIVED_TARGETS = ("rank", "riskadj", "resid_ret", "sector_ret")                       # forward-return-DERIVED target families (owner decision 2): each is unlocked only by a ladder measured on the SAME family (mllab.targets_eval)
FORWARD_RETURN_TARGETS = ("fwd_ret", "excess_ret")                                   # the ladder's label is the h-day forward return, cross-sectionally demeaned (``excess_ret_h`` in the ML lab's grammar); ``fwd_ret_h`` is the same return not demeaned
FEATURE_SPEC = "platform_panel: ret_1, ret_5, ret_21, ret_63, vol_21, vol_63, mom_252_21, dist_high_126 (cross-sectional rank normal scores)"


def _path(root) -> Path:
    return Path(root) / "mllab" / FILE


# ------------------------------------------------------------------------------------------------------------------ the identity of the data a ladder was run on
def price_hashes(prices, assets, start=None, end=None) -> dict:
    """``{asset: fingerprint}`` of the price column of each asset over ``[start, end]`` (values as float64 bytes, NaN kept, plus the dates' first, last and count). The ladder and a request compute it the same way from the
    prices each of them reads, so two different price histories under the same ticker differ here."""
    import numpy as np

    from ..utils.timeparse import as_timestamp

    start = None if start is None else as_timestamp(start, name="start", required=True, naive=True)
    end = None if end is None else as_timestamp(end, name="end", required=True, naive=True)
    out = {}
    window = prices.loc[start:end] if start is not None or end is not None else prices
    for a in assets:
        if a not in window.columns:
            continue
        col = window[a]
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(col.to_numpy(dtype=np.float64)).tobytes())
        h.update(f"{col.index[0]}|{col.index[-1]}|{len(col)}".encode() if len(col) else b"empty")
        out[str(a)] = h.hexdigest()[:16]
    return out


def ladder_dataset(prices, horizon: int, panel_hash: str | None = None, target: str = "excess_ret", extra: dict | None = None) -> dict:
    """The identity recorded with a ladder: the universe (ordered), the price window, the label and feature specification, the horizon, a content fingerprint of the panel actually used (``panel_hash``) and the
    per-asset fingerprints of the price history it read. ``prices`` are the prices the ladder's panel was built from. ``target`` is the label family the ladder measured (``excess_ret`` or one of
    :data:`DERIVED_TARGETS`); ``extra`` adds family-specific identity (the group map hash and its point-in-time status for ``sector_ret``, the benchmark for ``resid_ret``)."""
    if target not in FORWARD_RETURN_TARGETS and target not in DERIVED_TARGETS:
        raise ValueError(f"target must be one of {list(FORWARD_RETURN_TARGETS + DERIVED_TARGETS)}")
    assets = [str(c) for c in prices.columns]
    start, end = str(prices.index[0].date()), str(prices.index[-1].date())
    return {"version": IDENTITY_VERSION, "universe": assets, "start": start, "end": end, "target": f"{target}_{int(horizon)}", "target_kind": target, "target_family": "forward_return", "horizon": int(horizon), "features": FEATURE_SPEC,
            "label_lag": 0, "panel_hash": panel_hash, "asset_hashes": price_hashes(prices, assets, prices.index[0], prices.index[-1]), **(extra or {})}


def groups_hash(groups: dict | None) -> str | None:
    """A 16-hex fingerprint of an asset-to-group map (order independent): what ties a sector-relative ladder to the classification it used."""
    if not groups:
        return None
    return hashlib.sha256(json.dumps(sorted((str(k).upper(), str(v)) for k, v in groups.items())).encode()).hexdigest()[:16]


def request_identity(dataset: dict | None, prices=None, groups=None, benchmark: str | None = None) -> dict:
    """What a training request looks at: the target, horizon, explicit ``start`` / ``end`` (``None`` is the default window), the universe resolved to its assets and the ``prices`` the request will read (a frame, or a
    callable returning one: it is read only when a ladder exists to compare with). A request whose data cannot be read has ``prices`` None and is refused where an identity is required."""
    ds = dataset if isinstance(dataset, dict) else {}
    uni = ds.get("universe")
    return {"target": ds.get("target"), "horizon": ds.get("horizon"), "start": ds.get("start"), "end": ds.get("end"), "universe": uni, "prices": prices, "groups": groups, "benchmark": benchmark if benchmark is not None else ds.get("benchmark")}


def _target_kind(target) -> str | None:
    import re

    m = re.match(r"^([a-z_]+?)_(\d+)$", str(target or ""))
    return m.group(1) if m else None


def _day(x):
    from ..utils.timeparse import TimeInputError, as_timestamp

    try:
        return as_timestamp(x)
    except (ValueError, TypeError, TimeInputError):
        return None


def mismatches(ladder: dict, identity: dict | None) -> list:
    """The dimensions on which a request's data differs from the data the ladder was run on, each with the detail; ``[]`` means the ladder is for this request. THE RULE: a ladder unlocks a network only when (1) the
    horizon is the same (checked by the caller), (2) the request's target is a forward-return target (``fwd_ret`` or ``excess_ret``) at that horizon, the label the ladder measured, (3) the request's universe is a SUBSET OR EQUAL
    of the ladder's, (4) an explicit request ``start`` / ``end`` lies WITHIN the ladder's price window (an unset one reads the whole history, which can run past the ladder's window: later data is not fingerprinted, a stated limit), and (5) the price history
    of every requested asset over the ladder's window is byte-identical to what the ladder read (per-asset fingerprints). Subset and containment rather than equality, because a ladder on a wider panel is evidence
    about a narrower one, never the reverse. A record without an identity is legacy and never unlocks."""
    ds = ladder.get("dataset")
    if not isinstance(ds, dict) or not isinstance(ds.get("universe"), list):
        return ["identity: the ladder record carries no dataset identity (a legacy record): re-run the benchmark"]
    if identity is None:
        return []
    out = []
    kind = _target_kind(identity.get("target"))
    lad = ds.get("target_kind") or _target_kind(ds.get("target")) or "excess_ret"
    if kind in FORWARD_RETURN_TARGETS:
        if lad not in FORWARD_RETURN_TARGETS:
            out.append(f"target: the request trains on {identity.get('target')!r} (a forward return) but the ladder measured the {lad} family; a {lad} ladder does not unlock a forward-return network [ladder target: excess_ret]")
    elif kind in DERIVED_TARGETS:
        if lad != kind:
            out.append(f"target: the request trains on {identity.get('target')!r} (family {kind}) but the ladder measured {ds.get('target')!r} (family {lad}): a ladder unlocks only its own target family [ladder target: {kind}]")
        elif kind == "sector_ret":
            want, have = identity.get("groups"), ds.get("groups_hash")
            want = want() if callable(want) else want
            if isinstance(want, dict) and have is not None and groups_hash(want) != have:
                out.append("groups: the request's group map differs from the classification the sector_ret ladder used (a different map is a different target) [ladder target: sector_ret]")
        elif kind == "resid_ret" and identity.get("benchmark") is not None and ds.get("benchmark") is not None and identity.get("benchmark") != ds.get("benchmark"):
            out.append(f"benchmark: the request's residual target uses benchmark {identity.get('benchmark')!r} but the ladder used {ds.get('benchmark')!r} [ladder target: resid_ret]")
    else:
        out.append(f"target: {identity.get('target')!r} is not a forward-return target the benchmark gate supports (supported: {', '.join(FORWARD_RETURN_TARGETS + DERIVED_TARGETS)}); it stays refused (fail closed)")
    prices = identity.get("prices")
    if callable(prices):
        try:
            prices = prices()
        except Exception as exc:                                                    # noqa: BLE001
            LOG.warning("benchmark gate: the request's data could not be read: %s", exc)
            prices = None
    uni = identity.get("universe")
    assets = [str(c).upper() for c in prices.columns] if prices is not None else ([str(t).upper() for t in uni] if isinstance(uni, (list, tuple)) else None)
    if assets is None:
        out.append(f"universe: the request's universe {uni!r} could not be resolved to assets")
    else:
        extra = sorted(set(assets) - {str(a).upper() for a in ds["universe"]})
        if extra:
            out.append(f"universe: {len(extra)} requested asset(s) are not in the ladder's universe ({', '.join(extra[:8])}{'...' if len(extra) > 8 else ''}; the ladder covers {len(ds['universe'])})")
    lo, hi = _day(ds.get("start")), _day(ds.get("end"))
    for key, bound, ok in (("start", lo, lambda d: d >= lo), ("end", hi, lambda d: d <= hi)):
        want = identity.get(key)
        if want is None:
            continue
        d = _day(want)
        if d is None:
            out.append(f"dates: {key} {want!r} is not a date")
        elif bound is not None and not ok(d):
            out.append(f"dates: requested {key} {want} lies outside the ladder's window {ds.get('start')} to {ds.get('end')}")
    if prices is None:
        out.append("fingerprint: the request's price data could not be read to compare with the ladder")
    else:
        ref = {str(k).upper(): v for k, v in (ds.get("asset_hashes") if isinstance(ds.get("asset_hashes"), dict) else {}).items()}
        upper = {str(k).upper(): k for k in prices.columns}
        inside = {str(a).upper() for a in ds["universe"]}
        cols = [upper[a] for a in assets if a in upper and a in inside]
        mine = price_hashes(prices, cols, lo, hi) if lo is not None and hi is not None else {}
        bad = sorted(str(c) for c in cols if mine.get(str(c)) is None or mine.get(str(c)) != ref.get(str(c).upper()))
        if bad:
            out.append(f"fingerprint: the price history of {', '.join(bad[:8])}{'...' if len(bad) > 8 else ''} over {ds.get('start')} to {ds.get('end')} differs from the data the ladder was run on")
    return out


# ------------------------------------------------------------------------------------------------------------------ the record
def record_ladder(root, horizon: int, models, best: str, earned, request_hash: str | None = None, source: str = "platform", dataset: dict | None = None, target_metrics: dict | None = None,
                  partition: dict | None = None) -> dict:
    """Append one ladder run to the record (platform data only: a ladder on a simulated panel says nothing about the platform's data). ``dataset`` is the identity of the data it was run on
    (:func:`ladder_dataset`); a record without one is legacy and does not unlock a network."""
    rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "source": source, "horizon": int(horizon), "models": list(models), "best": best, "earned_complexity": list(earned), "request_hash": request_hash, "dataset": dataset}
    if target_metrics is not None:
        rec["target_metrics"] = target_metrics                                       # per model: the target family's metrics (mllab.targets_eval)
    if partition is not None:
        rec["partition"] = partition
    p = _path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":                                                   # a write cut short left a fragment: end it, so this ladder is a line of its own and is never glued onto the fragment
                f.write(b"\n")
        f.write((json.dumps(rec) + "\n").encode())
    return rec


def _warn_once(p, n: int, line: str, what: str) -> None:
    key = (str(p), n, hash(line))
    if key not in _WARNED:
        if len(_WARNED) > 1000:
            _WARNED.clear()
        _WARNED.add(key)
        LOG.warning("benchmark gate: %s line %d %s and is skipped", p, n, what)


def read_records(root, path=None) -> list:
    """The records of ``ladders.jsonl`` that are JSON objects, in file order. A line that is not JSON, or JSON that is not an object, is skipped with a logged warning (one damaged line never hides a valid ladder after it)."""
    p = Path(path) if path else _path(root)
    if not p.exists():
        return []
    rows = []
    for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            _warn_once(p, n, line, "is not JSON")
            continue
        if not isinstance(r, dict):
            _warn_once(p, n, line, f"is not a record ({type(r).__name__})")
            continue
        rows.append(r)
    return rows


def is_ladder(r: dict) -> bool:
    """A platform record of a real ladder: an integer horizon and a LIST of DISTINCT model names that holds the naive model and at least one linear baseline (ridge, lasso or enet): a null reference and a learned rung to
    compare with. ``['naive', 'naive']`` is not a ladder."""
    m = r.get("models")
    h = r.get("horizon")
    if r.get("source") != "platform" or isinstance(h, bool) or not isinstance(h, int) or not isinstance(m, list) or not all(isinstance(x, str) for x in m):
        return False
    d = set(m)
    return len(d) >= 2 and "naive" in d and bool(d & set(LINEAR))


def _ladders(root, horizon: int | None = None, models_required=()) -> list:
    return [r for r in read_records(root) if is_ladder(r) and (horizon is None or r["horizon"] == int(horizon)) and set(models_required) <= set(r["models"])]


def find(root, horizon: int, identity: dict | None = None, models_required=()) -> dict | None:
    """The latest recorded platform ladder at ``horizon`` that is a ladder (:func:`is_ladder`), carries a dataset identity and, when an ``identity`` of the request is given, matches it (:func:`mismatches`).
    ``models_required``: models the ladder must contain (a task-specific policy asks for more than naive plus a linear baseline: ``ml.factor_mlp`` needs ``enet`` as well)."""
    best = None
    for r in _ladders(root, horizon, models_required):
        if not mismatches(r, identity):
            best = r
    return best


def explain_missing(root, horizon: int, identity: dict | None = None, models_required=()) -> str:
    """Why no ladder unlocks this request, naming the dimensions that differ (horizon, target, universe, dates, fingerprint, identity) for the latest ladder at the horizon, or the horizons that exist."""
    at = _ladders(root, horizon, models_required)
    if not at:
        have = sorted({r["horizon"] for r in _ladders(root, None, models_required)})
        need = f" containing {', '.join(models_required)}" if models_required else ""
        return f"horizon: no benchmark ladder{need} exists at horizon {int(horizon)}" + (f" (ladders exist at horizons {have})" if have else " (none recorded)")
    return "; ".join(mismatches(at[-1], identity)) or "no ladder"


def window_note(root, horizon: int) -> str:
    """The window of the latest ladder at ``horizon`` and what it does not cover: a request with no explicit end reads the whole history, and rows after the ladder's end are not compared with the ladder (a stated limit; on the
    repository's real bundle 28.2% of the rows, 1468 of 5211, lie after the ladder's end). Empty when there is no ladder at the horizon."""
    at = _ladders(root, horizon)
    ds = at[-1].get("dataset") if at else None
    if not isinstance(ds, dict):
        return ""
    return f"the latest ladder at horizon {int(horizon)} covers {ds.get('start')} to {ds.get('end')}; price rows after {ds.get('end')} are not compared with it"


def env_mode() -> str:
    """The operator's mode: ``QUANT_BENCHMARK_GATE`` (``flag`` or ``enforce``), ``enforce`` when unset."""
    env = os.environ.get("QUANT_BENCHMARK_GATE", DEFAULT_MODE)
    if env not in ENV_MODES:
        raise ValueError(f"QUANT_BENCHMARK_GATE must be one of {list(ENV_MODES)}, got {env!r}")
    return env


def env_is_floor() -> bool:
    """True when the operator SET ``QUANT_BENCHMARK_GATE=enforce`` explicitly: then no request can lower the mode. Unset, ``enforce`` is only the default and a request may opt down explicitly."""
    raw = os.environ.get("QUANT_BENCHMARK_GATE")
    return raw is not None and raw != "flag"                                          # an invalid value fails CLOSED (env_mode refuses it too)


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
    if override is not None and len(override.strip()) > MAX_OVERRIDE:
        raise ValueError(f"benchmark_override is at most {MAX_OVERRIDE} characters (it is recorded with the run and in the event log); got {len(override.strip())}")
    return mode, (override.strip() if override else None)


def check(root, horizon: int, kind: str, body: dict | None = None, identity: dict | None = None) -> dict:
    """The gate for training a ``kind`` network at ``horizon`` on the data of ``identity`` (:func:`request_identity`; without it only the horizon is checked, which the up-front checks of a route that has not yet
    built its configuration do, and the configuration step then checks again with the data). Returns the record to store with the run; raises ``ValueError`` (with the way forward and the dimensions that differ)
    when mode ``enforce`` finds no ladder for this data, or mode ``off`` has no reason."""
    mode, override = mode_from(body)
    rec = find(root, horizon, identity)
    out = {"mode": mode, "kind": kind, "horizon": int(horizon), "status": "satisfied" if rec else "missing", "ladder": _summary(rec), "override": override,
           "validation_status": BENCHMARK_RECORDED if rec else UNVALIDATED}
    if rec is None and mode != "enforce":
        out["promotion_eligible"] = False
        out["promotion_blockers"] = ["unvalidated: trained without a benchmark ladder for its data (explicit opt-down)"]
    if not rec:
        out["mismatch"] = explain_missing(root, horizon, identity)
    if mode == "off":
        if not override:
            raise ValueError("benchmark_gate 'off' needs benchmark_override: a reason for training a neural network without a benchmark ladder (it is recorded with the run)")
        out["status"] = "overridden" if not rec else "satisfied"
        if not rec:
            out["warning"] = f"BENCHMARK WAIVED (benchmark_gate off): this {kind} network is trained without a benchmark ladder for its data at horizon {int(horizon)} ({out['mismatch']}); reason: {override}"
    elif not rec:
        tk = _target_kind((identity or {}).get("target"))
        tnote = f" with target '{tk}' (a ladder unlocks only its own target family) [ladder target: {tk}]" if tk in DERIVED_TARGETS else ""
        way = (f"run the benchmark ladder on the platform data at horizon {int(horizon)}{tnote} first (ML Lab, 'Linear versus nonlinear benchmarks', source platform, at least a naive and a ridge model), "
               "or opt out explicitly: benchmark_gate 'flag', or 'off' with benchmark_override (a reason)")
        note = window_note(root, horizon)
        if mode == "enforce":
            raise ValueError(f"no benchmark ladder exists for the platform data of this request at horizon {int(horizon)}: {out['mismatch']}{' (' + note + ')' if note else ''}. To proceed: {way}")
        out["warning"] = f"FLAGGED: this {kind} network is trained without a benchmark ladder for its data at horizon {int(horizon)} ({out['mismatch']}; {way})"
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


def _refusal(horizon, why: str | None = None) -> str:
    where = f"at horizon {horizon}" if horizon is not None else "(at any horizon)"
    way = "run the ML Lab's 'Linear versus nonlinear benchmarks' (source platform) first"
    note = window_note(app_root(), horizon) if horizon is not None else ""
    detail = f" ({why}{'; ' if why and note else ''}{note})" if (why or note) else ""
    if env_is_floor():
        return f"the operator requires a benchmark ladder before a neural network (QUANT_BENCHMARK_GATE=enforce) and none exists for the platform data {where}{detail}: {way}"
    return (f"a benchmark ladder is required before a neural network (the default policy, MASTER_SPEC 14) and none exists for the platform data {where}{detail}: {way}, "
            "or opt out explicitly (benchmark_gate 'flag', or 'off' with benchmark_override; CLI --benchmark-gate; QUANT_BENCHMARK_GATE=flag)")


def scope_mode() -> str:
    """The mode the library choke points apply: the request scope's (``collect`` / ``scope``: validated at the API against the operator's floor) when it names one, else the environment's (``enforce`` by default)."""
    req = getattr(_TL, "request", None) or {}
    if "benchmark_gate" in req:
        return mode_from(req)[0]
    return env_mode()


def read_events(root, limit: int = 50) -> list:
    """The last ``limit`` rows of ``mllab/gate_events.jsonl`` (newest last). A line that is not a JSON object is skipped with a logged warning."""
    p = Path(root) / "mllab" / "gate_events.jsonl"
    rows = read_records(root, p)
    return rows[-int(limit):]


def _brief(ds) -> dict | None:
    """The identity of a ladder for the status route: the universe size, the window, the target and the panel fingerprint (not the per-asset hashes)."""
    if not isinstance(ds, dict) or not isinstance(ds.get("universe"), list):
        return None
    return {"n_assets": len(ds["universe"]), "start": ds.get("start"), "end": ds.get("end"), "target": ds.get("target"), "panel_hash": ds.get("panel_hash")}


def _summary(rec: dict | None) -> dict | None:
    """The compact form of a ladder stored with a run and returned by the API: when it was run, its models and winner, and the identity in brief (not the per-asset fingerprints)."""
    if rec is None:
        return None
    return {**{k: rec.get(k) for k in ("at", "source", "horizon", "models", "best", "earned_complexity", "request_hash")}, "identity": _brief(rec.get("dataset"))}


def status(root) -> dict:
    """What the gate says about itself (``GET /api/ml/benchmark-gate``): the mode in force and why, the recorded platform ladders, the counts of every status in the event log (refusals included) and the latest events."""
    env = os.environ.get("QUANT_BENCHMARK_GATE")
    try:
        mode, problem = env_mode(), None
    except ValueError as exc:
        mode, problem = None, str(exc)
    ladders = [{**{k: r.get(k) for k in ("at", "horizon", "models", "best")}, "identity": _brief(r.get("dataset"))} for r in read_records(root) if r.get("source") == "platform" and isinstance(r.get("horizon"), int) and not isinstance(r.get("horizon"), bool)]
    events = read_events(root, 10000)
    counts: dict = {}
    for e in events:
        k = str(e.get("status"))
        counts[k] = counts.get(k, 0) + 1
    return {"mode": mode, "environment": env, "environment_problem": problem, "default": DEFAULT_MODE, "operator_floor": env_is_floor(), "modes": list(MODES),
            "ladder_horizons": sorted({r["horizon"] for r in ladders}), "ladders": ladders[-20:], "event_counts": counts, "events": events[-50:],
            "ladder_windows": {str(h): {"start": l["identity"]["start"], "end": l["identity"]["end"]} for l in ladders if l.get("identity") for h in [l["horizon"]]},
            "window_limit": "A request with no explicit end reads the whole price history; rows after a ladder's end are not compared with it (on the repository's real bundle 28.2% of rows, 1468 of 5211, lie after the ladder's end). The unlock rule is unchanged: an explicit request end must lie within the ladder's window.",
            "policy": "A neural network needs a recorded benchmark ladder run on the data it trains on (platform source; same horizon and forward-return target; the request's universe a subset of the ladder's, its dates inside the ladder's window, its price history identical; distinct models including naive and a linear baseline). A legacy record without a dataset identity does not count. Default enforce; 'flag' (warn and record) and 'off' (needs a reason) are explicit opt-ins "
                      "that no operator floor (QUANT_BENCHMARK_GATE=enforce) allows. A policy and integrity control, not a security boundary: it checks that a ladder record exists, not that the network beat it.",
            "covers": "the ML experiment path: /api/ml/* routes, training_api.prepare, ml.experiments.run_experiment, ml.models.make_model (CLI, re-runs), the backtest deep_window and deep_representation models, chronos / timesfm and ml_factor_model mlp (same ladder rule on the backtest's prices). Task-specific policies (benchmarks.policy, GET /api/ml/benchmark-policies) cover the distributional MDN / ProbabilisticNN, Scenarios wgan_gp / factor_vae / diffusion, the network GNN and deep hedging (inline benchmarks) and define, without a runner, the neural SDE, PINN, graph_forecast and rl.deep (exploratory-only). Not: the forward-return ladder is not their benchmark and this gate does not check them.",
            "target_families": list(FORWARD_RETURN_TARGETS + DERIVED_TARGETS), "policy_registry": "/api/ml/benchmark-policies"}


def guard(cfg: dict, prices=None) -> None:
    """The library choke point (``ml.experiments.run_experiment``): with the default ``enforce`` (or an explicit one) a neural model is refused unless a platform ladder run on the request's data exists at its horizon (``prices``:
    the frame, or a callable returning it, the run will read; without it only the horizon is checked); a request that opted down at the ML API (its scope is carried into the job) or ``QUANT_BENCHMARK_GATE=flag`` skips it
    (the API already recorded the flag). Raises ``ValueError``."""
    kinds = neural_in(model_kinds(cfg.get("model")))
    if not kinds:
        return
    mode = scope_mode()
    if mode != "enforce":
        return
    ds = cfg.get("dataset") or {}
    horizon = int(ds.get("horizon") or 21)
    identity = request_identity(ds, prices) if prices is not None else None
    ladder = find(app_root(), horizon, identity)
    if ladder is None:
        why = explain_missing(app_root(), horizon, identity)
        log_event(app_root(), {"mode": "enforce", "status": "refused", "kind": "+".join(kinds), "horizon": horizon}, "ml.experiments.run_experiment", why)
        raise ValueError(_refusal(horizon, why))


_DIAG = threading.local()


@contextlib.contextmanager
def diagnostic_scope(reference_prices, cutoff, reason: str = "causality check"):
    """An explicit, LOGGED diagnostic scope for a counterfactual copy of benchmarked data (``framework.validate.check_causality`` replaces every price after ``cutoff`` with noise and re-runs the model). Inside it,
    ``guard_data`` accepts a price frame that is IDENTICAL to ``reference_prices`` up to and including ``cutoff`` (same assets, same dates, same values) by looking up the ladder of the REFERENCE data; a frame that differs
    on or before the cutoff, or any frame outside the scope, is judged on its own fingerprint and refused as before. The scope never opts the gate down, never applies to a trained model's output, and every use is a gate event with mode 'diagnostic'."""
    from ..utils.timeparse import as_timestamp

    prior = getattr(_DIAG, "scope", None)
    _DIAG.scope = {"reference": reference_prices, "cutoff": as_timestamp(cutoff, name="cutoff", required=True, naive=True), "reason": reason}     # a malformed cutoff is an error, not a silently inert scope
    try:
        yield
    finally:
        _DIAG.scope = prior


def _diagnostic_reference(prices):
    """The reference frame to look the ladder up with, when ``prices`` is a counterfactual copy of the active diagnostic scope's reference up to its cutoff; else ``None``."""
    sc = getattr(_DIAG, "scope", None)
    if sc is None or sc["cutoff"] is None or callable(prices) or prices is None:
        return None
    ref = sc["reference"]
    try:
        if list(prices.columns) != list(ref.columns) or not prices.index.equals(ref.index):
            return None
        head = prices.index <= sc["cutoff"]
        if not head.any() or not np.array_equal(prices.loc[head].to_numpy(), ref.loc[head].to_numpy(), equal_nan=True):
            return None
    except (AttributeError, TypeError, ValueError):
        return None
    return ref


def _label(status: str, mode: str, why: str | None, policy: str | None) -> dict:
    """The benchmark status a forecaster built behind ``guard_data`` carries (``ForecastPanel.validation``): unvalidated when the gate was opted down without a ladder, ``benchmark_recorded`` when a ladder exists (the network itself was not compared with it, so never promotion-eligible)."""
    unval = status != "satisfied"
    return {"validation_status": UNVALIDATED if unval else BENCHMARK_RECORDED, "promotion_eligible": False, "mode": mode, "policy": policy, "ladder": status,
            "label": ("UNVALIDATED: trained without a benchmark ladder for its data (" + (why or mode) + "); not eligible for promotion or downstream strategy use" if unval
                      else "a benchmark ladder exists for this data; the network was not compared with it: not validated, not promotion-eligible")}


def guard_data(kind: str, horizon: int, prices, universe=None, route: str = "strategies.deep_window", policy: str | None = None, models_required=()) -> dict:
    """The gate for a forecaster that is built outside the ML experiment path but reads a price frame directly (the backtest's ``deep_window`` model). Same rule as :func:`guard`: under ``enforce`` (the default; an
    explicit request scope or ``QUANT_BENCHMARK_GATE=flag`` opts down) a platform ladder at ``horizon`` that was run on these prices (universe a subset of the ladder's, identical price history over the ladder's window,
    forward-return label) must exist. ``prices`` is a frame or a callable returning one. ``policy`` names the benchmark policy of the architecture (``benchmarks.policy``) and ``models_required`` the models its
    ladder must contain; both are recorded with the event. Raises ``ValueError`` and logs the refusal. Returns the benchmark status label (``validation_status`` ``unvalidated`` when opted down without a ladder, else
    ``benchmark_recorded``) for the caller to attach to its output."""
    mode = scope_mode()                                                                # every kind of the caller is a neural network (it trains one in every fold), so no kind filter
    ref = _diagnostic_reference(prices)
    if ref is not None:
        log_event(app_root(), {"mode": "diagnostic", "status": "diagnostic", "kind": kind, "horizon": int(horizon)}, route + (f" ({policy})" if policy else ""), getattr(_DIAG, "scope")["reason"])
        prices = ref                                                                   # the counterfactual copy is the SAME data up to the cutoff: the ladder of the real data is the reference
    identity = request_identity({"target": f"fwd_ret_{int(horizon)}", "horizon": int(horizon), "universe": list(universe) if universe is not None else None}, prices)
    root = app_root()
    tag = f" [policy {policy}]" if policy else ""
    if mode != "enforce":                                                              # opted down (flag / off): train, but leave the trace the ML path leaves (event row and a warning)
        rec = find(root, int(horizon), identity, models_required)
        status_ = "satisfied" if rec is not None else "missing"
        why = None if rec is not None else explain_missing(root, int(horizon), identity, models_required)
        log_event(root, {"mode": mode, "status": status_, "kind": kind, "horizon": int(horizon)}, route + (f" ({policy})" if policy else ""), why)
        if rec is None:
            warnings.warn(f"FLAGGED, UNVALIDATED: this {kind} network ({route}{tag}) is trained without a benchmark ladder for its data at horizon {int(horizon)} ({why}; mode {mode}); it is not validated and not promotion-eligible", RuntimeWarning, stacklevel=3)
        return _label(status_, mode, why, policy)
    if find(root, int(horizon), identity, models_required) is None:
        why = explain_missing(root, int(horizon), identity, models_required)
        log_event(root, {"mode": "enforce", "status": "refused", "kind": kind, "horizon": int(horizon)}, route + (f" ({policy})" if policy else ""), why)
        raise ValueError(_refusal(int(horizon), why) + tag)
    return _label("satisfied", "enforce", None, policy)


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


def _kind_key(k) -> str:
    return str(k).strip().lower().replace("-", "_").replace(" ", "_")


def neural_in(kinds) -> list:
    """The neural kinds among ``kinds``, matched case-, padding- and separator-insensitively (``'LSTM '`` and ``'Recurrent-PPO'`` are the networks ``lstm`` and ``recurrent_ppo``); the canonical names are returned."""
    known = neural_kinds()
    return sorted({_kind_key(k) for k in kinds if isinstance(k, str)} & known)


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


def enforce(root, horizon: int, kinds, body, route: str = "", identity: dict | None = None) -> dict | None:
    """The gate for building the neural ``kinds`` of one request step at ``horizon``. Applies the mode of the request (merged with the request-level settings of the enclosing scope), logs the build in
    ``gate_events.jsonl`` (a REFUSAL too, with its reason), gathers the record for the response and returns it. Raises ``ValueError`` when the gate refuses. Returns ``None`` when no kind is neural."""
    kinds = neural_in(kinds)
    if not kinds:
        return None
    own = {k: body[k] for k in KEYS if isinstance(body, dict) and k in body}
    req = {**(getattr(_TL, "request", None) or {}), **own}
    label = "+".join(kinds)
    try:
        rec = check(root, horizon, label, req, identity)
    except ValueError as exc:
        log_event(root, {"mode": req.get("benchmark_gate", os.environ.get("QUANT_BENCHMARK_GATE", DEFAULT_MODE)), "status": "refused", "kind": label, "horizon": horizon, "override": req.get("benchmark_override")}, route, str(exc))
        raise
    log_event(root, rec, route)
    recs = getattr(_TL, "recs", None)
    if recs is not None:
        item = {k: rec[k] for k in ("mode", "status", "kind", "horizon", "override", "warning", "validation_status", "promotion_eligible", "promotion_blockers") if k in rec}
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
    worst = min((r["status"] for r in recs), key=lambda s: order.get(s, 0))
    return {"status": worst, "builds": recs, "warning": next((r["warning"] for r in recs if r.get("warning")), None), "validation_status": UNVALIDATED if any(r.get("validation_status") == UNVALIDATED for r in recs) else BENCHMARK_RECORDED}


def find_any(root) -> dict | None:
    """The latest recorded platform ladder at ANY horizon that is a ladder (:func:`is_ladder`) with a dataset identity."""
    best = None
    for r in _ladders(root):
        if not mismatches(r, None):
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
        why = "no ladder with a dataset identity (a legacy record does not count: re-run the benchmark)" if read_records(app_root()) else None
        log_event(app_root(), {"mode": "enforce", "status": "refused", "kind": "+".join(kinds), "horizon": None}, "ml.models.make_model", why or "no benchmark ladder")
        raise ValueError(_refusal(None, why))
