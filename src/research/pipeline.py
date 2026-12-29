"""The research pipeline as a checked chain (MASTER_SPEC section 5.3).

    Data -> Features -> Market State -> Forecasts -> Statistical Evidence -> Alpha Combination -> Portfolio Construction -> Risk -> Execution -> Realised Outcomes -> Attribution -> Monitoring -> Retraining

``PipelineRun`` records one pass through the chain as typed stage records (an artifact id, the instant it describes, its parents, a content hash) and *validates* it: parents belong to earlier stages, no
stage up to execution describes an instant after the decision, outcomes are realised strictly after the decision, retraining follows monitoring, and a PROSPECTIVE run was recorded before its first outcome
(a batch run may be recorded afterwards; it is then historical, never prospective, evidence). It records and checks; it does not run models. Stages may be skipped (a study without an execution model), and
the run says which; ``complete`` is true only when all thirteen are present.

``StreamEvaluator`` is the incremental side: a sequential (anytime-valid) evidence stream that takes settled outcomes one at a time and gives, after each, exactly what the batch analysis of the same
prefix gives (tested), so a prospective ledger can be evaluated as it grows without a second code path. ``from_ledger`` builds a prospective run from a ledger commitment and its settlement.
"""

from __future__ import annotations

import contextvars
import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..ml.prospective import MAX_FILL_LAG_BDAYS, record_deadline
from ..ml.provenance import canon
from ..validation import sequential as sq
from ..utils.timeparse import refuse_naive_clock_time
from .contracts import ts

STAGES = ("data", "features", "market_state", "forecasts", "evidence", "alpha_combination", "portfolio", "risk", "execution", "outcomes", "attribution", "monitoring", "retraining")
OBSERVED_STAGES = ("data", "features", "market_state")                           # what was OBSERVED at as_of: it cannot be recorded before as_of in any mode (a forecast made ahead of its decision can)
PRE_DECISION = STAGES[:STAGES.index("outcomes")]                                    # everything up to and including execution describes what was known at the decision
MODES = ("batch", "prospective")


MAX_RECORD_LAG_BDAYS = MAX_FILL_LAG_BDAYS          # a prospective run's pre-decision records must be written strictly before decision_time + this many business days: the prospective ledger's cap, from the same function (``record_deadline``)


class PipelineError(ValueError):
    """A stage record that cannot belong to the chain."""


_BUILT_BY_RUN: contextvars.ContextVar = contextvars.ContextVar("stage_record_built_by_run", default=False)


@dataclass(frozen=True)
class StageRecord:
    stage: str
    artifact_id: str
    as_of: pd.Timestamp
    parents: tuple = ()
    content_hash: str = ""
    recorded_at: pd.Timestamp | None = None
    note: str = ""

    def __post_init__(self):
        object.__setattr__(self, "as_of", ts(self.as_of, "as_of"))                                   # a number, a flag or 'now' is refused here too, not only through PipelineRun.add
        if self.recorded_at is not None:
            object.__setattr__(self, "recorded_at", ts(self.recorded_at, "recorded_at"))
            if self.recorded_at < self.as_of and not _BUILT_BY_RUN.get():                                 # a record built by PipelineRun.add may be made BEFORE the decision it is as of (a prospective record); a record built on its own may not
                raise ValueError(f"StageRecord: recorded_at ({self.recorded_at}) is before as_of ({self.as_of}): a stage cannot be recorded before the moment its data is as of")


@dataclass
class PipelineRun:
    run_id: str
    decision_time: pd.Timestamp
    mode: str = "batch"
    records: dict = field(default_factory=dict)
    naive_clock: str = "refuse"                      # 'refuse' (strict) or 'utc' (the explicit legacy policy: a zone-less clock time is read as UTC)

    def __post_init__(self):
        if self.mode not in MODES:
            raise PipelineError(f"mode must be one of {MODES}")
        if self.naive_clock not in ("refuse", "utc"):
            raise PipelineError("naive_clock must be 'refuse' or 'utc'")
        if self.naive_clock == "refuse":
            refuse_naive_clock_time(self.decision_time, "decision_time", PipelineError)
        self.decision_time = ts(self.decision_time, "decision_time")
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name, value):
        """The decision time, mode and run id are fixed when the run is created: a reassigned decision time would erase a look-ahead finding (problems() compares every record with it)."""
        if name in ("run_id", "decision_time", "mode") and self.__dict__.get("_sealed"):
            raise AttributeError(f"PipelineRun.{name} is fixed when the run is created (it is what every record is judged against); start a new run instead")
        object.__setattr__(self, name, value)

    def add(self, stage: str, artifact_id: str, as_of, parents=(), content: object = None, recorded_at=None, note: str = "") -> StageRecord:
        if stage not in STAGES:
            raise PipelineError(f"unknown stage {stage!r}; stages are {STAGES}")
        if not artifact_id or artifact_id in self.records:
            raise PipelineError(f"artifact id {artifact_id!r} is empty or already recorded: records are append-only")
        parents = tuple(parents)
        for p in parents:
            if p not in self.records:
                raise PipelineError(f"parent {p!r} of {artifact_id!r} is not recorded")
            if STAGES.index(self.records[p].stage) >= STAGES.index(stage):
                raise PipelineError(f"parent {p!r} is at stage {self.records[p].stage!r}, not before {stage!r}")
        if self.naive_clock == "refuse":
            refuse_naive_clock_time(as_of, "as_of", PipelineError)           # the strict scalar-time gate (one rule for every store)
            refuse_naive_clock_time(recorded_at, "recorded_at", PipelineError)
        a = ts(as_of, "as_of")
        token = _BUILT_BY_RUN.set(True)
        try:
            r = StageRecord(stage, str(artifact_id), a, parents, "" if content is None else hashlib.sha256(canon(content).encode()).hexdigest(), None if recorded_at is None else ts(recorded_at, "recorded_at"), note)
        finally:
            _BUILT_BY_RUN.reset(token)
        self.records[r.artifact_id] = r
        return r

    # ------------------------------------------------------------------------------------------------------------- validation
    def problems(self) -> list[str]:
        out: list[str] = []
        for r in self.records.values():
            i = STAGES.index(r.stage)
            for p in r.parents:
                par = self.records[p]
                if r.as_of < par.as_of:
                    out.append(f"{r.artifact_id} ({r.stage}) describes {r.as_of} before its parent {p} ({par.stage}) at {par.as_of}")
            if (self.mode != "prospective" or r.stage not in PRE_DECISION or r.stage in OBSERVED_STAGES) and r.recorded_at is not None and r.recorded_at < r.as_of:       # only a prospective run records BEFORE the moment its data is as of (the decision still to come); in any other mode that is an availability contradiction
                out.append(f"{r.artifact_id} ({r.stage}) was recorded at {r.recorded_at}, before the moment its data is as of ({r.as_of}): only the decision-side stages of a prospective run may record ahead of their as-of (an outcome or evaluation cannot be recorded before it was realised)")
            if r.stage in PRE_DECISION and r.as_of > self.decision_time:
                out.append(f"{r.artifact_id} ({r.stage}) is dated {r.as_of}, after the decision at {self.decision_time}: look-ahead")
            if r.stage == "outcomes" and not r.as_of > self.decision_time:
                out.append(f"outcome {r.artifact_id} is realised at {r.as_of}, not after the decision at {self.decision_time}")
            if r.stage == "retraining" and not any(self.records[p].stage == "monitoring" for p in r.parents):
                out.append(f"retraining {r.artifact_id} does not follow a monitoring record")
            if i > 0 and not r.parents and r.stage not in ("data",):
                out.append(f"{r.artifact_id} ({r.stage}) has no parent: nothing in the chain explains where it came from")
        outcomes = [r for r in self.records.values() if r.stage == "outcomes"]
        if self.mode == "prospective":
            first = min((o.as_of for o in outcomes), default=None)
            lag_end = record_deadline(self.decision_time)          # the ledger's own cap (decision + MAX_FILL_LAG_BDAYS business days, time of day kept, no holiday calendar): a record at or after it is a replay
            for r in self.records.values():
                if r.stage in PRE_DECISION:
                    if r.recorded_at is None:
                        out.append(f"prospective run: {r.artifact_id} ({r.stage}) has no recorded_at, so it cannot be shown to precede the outcome")
                    elif first is not None and not r.recorded_at < first:
                        out.append(f"prospective run: {r.artifact_id} ({r.stage}) was recorded at {r.recorded_at}, not before the first outcome at {first}: this is historical, not prospective, evidence")
                    if r.recorded_at is not None and r.recorded_at >= lag_end:
                        out.append(f"prospective run: {r.artifact_id} ({r.stage}) was recorded at {r.recorded_at}, not before {lag_end} (the decision at {self.decision_time} plus {MAX_RECORD_LAG_BDAYS} business day; Monday-Friday, no exchange holiday calendar) "
                                   "(the same bound as the prospective ledger's fill-lag cap): the path the forecast is about was already public, so this is not prospective evidence")
        return out

    def validate(self) -> None:
        p = self.problems()
        if p:
            raise PipelineError("; ".join(p))

    @property
    def present(self) -> list[str]:
        return [s for s in STAGES if any(r.stage == s for r in self.records.values())]

    @property
    def skipped(self) -> list[str]:
        return [s for s in STAGES if s not in self.present]

    @property
    def complete(self) -> bool:
        return not self.skipped and not self.problems()

    def lineage(self, artifact_id: str) -> list[str]:
        """Every ancestor of an artifact, nearest first (breadth first)."""
        seen, order, queue = set(), [], [artifact_id]
        while queue:
            a = queue.pop(0)
            for p in self.records[a].parents:
                if p not in seen:
                    seen.add(p)
                    order.append(p)
                    queue.append(p)
        return order

    def digest(self) -> str:
        """Equal digests mean the same stages, instants, parents and content hashes (``recorded_at`` and notes are excluded: they say when it was written down, not what it is)."""
        body = [(r.stage, r.artifact_id, str(r.as_of), r.parents, r.content_hash) for r in sorted(self.records.values(), key=lambda r: (STAGES.index(r.stage), r.artifact_id))]
        return hashlib.sha256(canon({"run": self.run_id, "mode": self.mode, "decision_time": str(self.decision_time), "records": body}).encode()).hexdigest()[:20]

    def summary(self) -> dict:
        return {"run_id": self.run_id, "mode": self.mode, "decision_time": str(self.decision_time), "present": self.present, "skipped": self.skipped, "complete": self.complete, "problems": self.problems(),
                "digest": self.digest(), "records": [{"stage": r.stage, "artifact_id": r.artifact_id, "as_of": str(r.as_of), "parents": list(r.parents), "recorded_at": None if r.recorded_at is None else str(r.recorded_at)}
                                                       for r in sorted(self.records.values(), key=lambda r: (STAGES.index(r.stage), r.artifact_id))]}


def from_ledger(commitment: dict, settlement: dict | None = None) -> PipelineRun:
    """A prospective run from a ``ml.prospective`` commitment (and its first settlement): data -> forecasts -> portfolio (if weights were committed) -> outcomes. The commitment's own creation time is its ``recorded_at``."""
    from .contracts import decision_from_commitment, forecasts_from_commitment, outcome_from_settlement

    cid = str(commitment["commitment_id"])
    decision = ts(commitment["decision_ts"], "decision_ts")
    recorded = commitment.get("created_at") or commitment.get("committed_at")
    run = PipelineRun(run_id=cid, decision_time=decision, mode="prospective")
    run.add("data", f"{cid}:data", commitment.get("data_cutoff") or decision, content=commitment.get("data_hash") or commitment.get("data_cutoff"), recorded_at=recorded)
    fc = forecasts_from_commitment(commitment)
    run.add("forecasts", f"{cid}:forecasts", decision, parents=(f"{cid}:data",), content=[(f.asset, f.value) for f in fc], recorded_at=recorded)
    last = f"{cid}:forecasts"
    d = decision_from_commitment(commitment)
    if d is not None:
        run.add("portfolio", f"{cid}:portfolio", decision, parents=(last,), content=dict(d.weights), recorded_at=recorded)
        last = f"{cid}:portfolio"
    if settlement is not None:
        o = outcome_from_settlement(commitment, settlement)
        run.add("outcomes", o.outcome_id, o.realised_at, parents=(last,), content=dict(o.outcomes))
    return run


# ------------------------------------------------------------------------------------------------------------------ incremental evaluation
class StreamEvaluator:
    """Sequential evidence on a stream of bounded outcomes (for example settled rank ICs scaled into ``[lower, upper]``). ``append`` adds an outcome and returns the evidence so far; the answer after ``n`` outcomes
    is the batch analysis of those ``n`` (one code path). The property that makes this valid, tested against the full-series e-process path, is that the value at ``n`` does not depend on later outcomes (the betting
    strategies are predictable). Bounds, null and ``alpha`` are fixed at construction."""

    def __init__(self, lower: float, upper: float, null_mean: float = 0.0, alpha: float = 0.05, side: str = "greater", grid: int = 101):
        if not lower < upper:
            raise PipelineError("lower must be below upper")
        self.cfg = dict(null_mean=null_mean, lower=lower, upper=upper, alpha=alpha, side=side, grid=grid)
        self.values: list[float] = []

    def append(self, x: float) -> dict:
        x = float(x)
        if not np.isfinite(x) or not (self.cfg["lower"] <= x <= self.cfg["upper"]):
            raise PipelineError(f"outcome {x} is not a finite number inside [{self.cfg['lower']}, {self.cfg['upper']}]: the bounds are part of the guarantee")
        self.values.append(x)
        return self.evidence()

    def evidence(self) -> dict:
        n = len(self.values)
        if n < 2:
            return {"n": n, "final_e": 1.0, "rejected": False, "note": "fewer than two outcomes: no evidence yet"}
        c = self.cfg
        r = sq.sequential_mean_test(np.asarray(self.values), c["null_mean"], c["lower"], c["upper"], alpha=c["alpha"], side=c["side"], grid=c["grid"], every=max(1, n))
        m = r["mixture"]
        return {"n": n, "final_e": m["final_e"], "anytime_valid_p": m["anytime_valid_p"], "rejected": bool(m["rejections"][f"{c['alpha']:g}"]["rejected"]), "log10_e": m["final_log10_e"]}
