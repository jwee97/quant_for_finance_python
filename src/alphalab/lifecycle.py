"""Prospective alpha validation, promotion and retirement (MASTER_SPEC 13: prospective alpha validation, alpha promotion and retirement criteria).

**Prospective validation** reuses the platform's immutable prospective ledger (:mod:`src.ml.prospective`: commitments are written once with a server-side timestamp, replays are labelled and never count,
settlements are appended in versions) and the anytime-valid evidence on its settled rank ICs (:func:`src.validation.evidence_engine.ledger_evidence`). This module adds the alpha-specific thin layer: a
strategy-version naming convention (``alpha:<name>@<version>``), commitment of a signal's cross-section on a decision date, and settlement from realised prices ONLY once the whole forward window is
observable (a window that has not completed refuses to settle). A backtest of the same signal on past data is a replay, whatever it is called.

**Promotion and retirement** (:class:`Policy`, :func:`evaluate_stage`) is a rule set, declared before looking at results, that maps the evidence about an alpha to one of ``promote``, ``hold`` or
``retire``. Stages: ``research -> candidate -> paper -> live`` and ``retired``. Every criterion is reported with its value, its threshold and whether it passed; a criterion whose evidence is MISSING counts as
not passed (absence of evidence is not evidence), and a retirement trigger overrides everything. The thresholds are CONVENTIONS chosen for this platform (the default hurdle ``t >= 3`` follows the
multiple-testing literature's rule of thumb; the others are stated defaults), not theorems: they are meant to be changed deliberately and recorded, and the decision record carries a hash of the policy
and of the evidence so that a later reader can see exactly what was decided on what.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..ml import prospective as pr
from ..validation import evidence_engine as ee
from src.utils.timeparse import as_timestamp

STAGES = ("research", "candidate", "paper", "live", "retired")


# ------------------------------------------------------------------------------------------------------------------ prospective ledger
def strategy_version(name: str, version: str = "1") -> str:
    if not str(name).strip() or not str(version).strip():
        raise ValueError("an alpha needs a name and a version")
    return f"alpha:{str(name).strip()}@{str(version).strip()}"


def commit_signal(registry, name: str, version: str, decision_ts, signal_row: pd.Series, horizon: int, universe_version: str = "default", data_cutoff=None, fit_cutoff=None, model_created=None, label_start=None,
                  actor: str = "alpha_lab", now: float | None = None, rule_based: bool = False) -> dict:
    """Commit one date's signal values (``signal_row``: asset -> value, missing dropped) to the ledger. ``now`` is for tests only; the API never passes it. Returns the ledger's reply (classification
    ``prospective`` or ``replay`` with the reasons). The classification rests on the ledger's clock and the decision timestamp, not on caller-declared fields: a ``label_start`` more than
    ``prospective.MAX_FILL_LAG_BDAYS`` business days after the decision is capped, so a historical decision cannot be disguised as prospective.

    The fit cutoff defaults to the decision date (the signal is computed from data up to it). With a ``model_created`` before the decision that is a fit AFTER the model's creation, which the ledger's order rule (a model
    cannot be fitted on data that arrived after it was created) classifies as a replay. A caller states the truth: pass the real ``fit_cutoff`` and ``model_created``, or ``rule_based=True`` for a fixed rule that was
    written at ``model_created`` and never fitted afterwards (then ``fit_cutoff`` is ``model_created``). Both are caller claims recorded with the commitment; nothing here relaxes the rule."""
    row = signal_row.dropna()
    if len(row) < 5:
        raise ValueError("a commitment needs at least 5 assets with a signal value (a rank IC needs a cross-section)")
    if fit_cutoff is None and rule_based and model_created is not None:                       # a FIXED RULE (nothing is fitted after the rule was written): its fit cutoff is its creation; the ledger's order rule (fit cutoff not after model creation) is unchanged
        fit_cutoff = model_created
    return pr.commit(registry, strategy_version=strategy_version(name, version), decision_ts=decision_ts, universe_version=universe_version, horizon=int(horizon),
                     forecasts={str(k): float(v) for k, v in row.items()}, data_cutoff=data_cutoff if data_cutoff is not None else decision_ts, fit_cutoff=fit_cutoff if fit_cutoff is not None else decision_ts,
                     model_created=model_created, label_start=label_start, actor=actor, now=now)


@checked_counts(positive=('horizon',), whole=('horizon',))
def settle_from_prices(registry, commitment_id: str, decision_ts, horizon: int, prices: pd.DataFrame, actor: str = "alpha_lab", now: float | None = None) -> dict:
    """Settle a commitment with the realised return of each asset from the close of the decision date to the close ``horizon`` trading days later, taken from ``prices``. Refuses when the prices do not yet
    cover the whole window (an incomplete window is not an outcome)."""
    dts = as_timestamp(decision_ts, name="decision_ts", naive=True, required=True)
    px = prices.sort_index()
    if dts not in px.index:
        raise ValueError("the decision date is not in the price history")
    terms = pr.commitment_terms(registry, commitment_id)
    if int(horizon) != terms["horizon"] or dts != terms["decision_ts"]:
        raise ValueError(f"the settlement uses horizon {int(horizon)} and decision {dts.date()} but the commitment was written for horizon {terms['horizon']} and decision {terms['decision_ts'].date()}")
    pos = px.index.get_loc(dts)
    if pos + int(horizon) >= len(px):
        raise ValueError(f"the {int(horizon)}-day window after {dts.date()} is not complete in the price history (last date {px.index[-1].date()}): it cannot be settled yet")
    out = (px.iloc[pos + int(horizon)] / px.iloc[pos] - 1.0).dropna()
    return pr.settle(registry, commitment_id, {str(k): float(v) for k, v in out.items()}, actor=actor, now=now)


def prospective_evidence(registry, name: str, version: str = "1", horizon: int = 1, alpha: float = 0.05, reference_ic: float | None = None, delta: float = 0.02) -> dict:
    """The ledger's counts (prospective versus replay) and the sequential evidence on the settled prospective rank ICs. Replays never count."""
    sv = strategy_version(name, version)
    counts = pr.counts(registry, sv)
    ev = ee.ledger_evidence(registry, sv, horizon, alpha, reference_ic, delta)
    return {"strategy_version": sv, "counts": counts, "evidence": ev}


def evidence_summary(out: dict) -> dict:
    """The fields of :func:`prospective_evidence` that the promotion policy reads: ``prospective_decisions`` (settled prospective decisions, replays excluded), ``prospective_e`` (final e-value of the mixture
    e-process against 'mean IC <= 0', ``None`` while the ledger is too thin) and the mean settled IC."""
    ev = out["evidence"]
    e = ev.get("analysis", {}).get("mixture", {}).get("final_e") if ev.get("eligibility") == "ok" else None
    ic = ev.get("ic")
    return {"prospective_decisions": int(out["counts"]["prospective"]["settled"]), "prospective_e": None if e is None else float(e), "mean_settled_ic": float(np.mean(ic)) if ic else None}


# ------------------------------------------------------------------------------------------------------------------ promotion policy
@dataclass(frozen=True)
class Policy:
    """Declared thresholds. ``None`` for a threshold switches that criterion off. Defaults are conventions (see the module docstring)."""

    min_dates: int = 500                       # research -> candidate: enough history to say anything
    min_abs_t: float = 3.0                     # HAC t of the mean IC (Harvey-Liu-Zhu rule of thumb for a family-wide hurdle)
    require_adjusted: bool = True              # must survive the family's multiple-testing correction (Holm or e-BH)
    min_ic_stability: float = 0.6              # share of blocks of the history with the sign of the whole-sample mean
    min_incremental_share: float = 0.5         # share of the IC kept after removing the existing signals
    min_marginal_t: float | None = 2.0         # t of the alpha against the existing alphas' returns
    cost_margin: float = 2.0                   # break-even cost must be at least this multiple of the assumed cost
    max_turnover_per_year: float | None = 60.0
    capacity_multiple: float = 2.0             # estimated capacity at least this multiple of planned capital
    min_prospective_decisions: int = 30        # candidate -> paper: settled prospective decisions on the ledger
    min_prospective_e: float = 20.0            # e-value (1/alpha) of the prospective IC process
    max_decay_alarms: int = 0                  # monitor alarms tolerated
    live_min_prospective_decisions: int = 60   # paper -> live
    retire_marginal_t: float | None = 1.0      # retire when the alpha adds nothing to the others
    retire_if_alarm: bool = True
    retire_breakeven_multiple: float = 1.0     # retire when the break-even cost falls to the assumed cost
    retire_prospective_e_against: float | None = 20.0   # e-value for "the IC is below its reference" that retires
    notes: dict = field(default_factory=dict)


DEFAULT = Policy()


def _chk(name, required, value, threshold, passed, why):
    return {"criterion": name, "required_for": required, "value": value, "threshold": threshold, "passed": passed, "status": "missing" if passed is None else ("passed" if passed else "failed"), "why": why}


def _ge(name, req, v, thr, why):
    if thr is None:
        return None
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return _chk(name, req, None, thr, None, why + " (evidence missing: counts as not passed)")
    return _chk(name, req, float(v), thr, bool(v >= thr), why)


def _le(name, req, v, thr, why):
    if thr is None:
        return None
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return _chk(name, req, None, thr, None, why + " (evidence missing: counts as not passed)")
    return _chk(name, req, float(v), thr, bool(v <= thr), why)


def requirements(stage: str, ev: dict, policy: Policy, assumed_cost_bps: float, planned_capital: float | None) -> list[dict]:
    """The checks required to leave ``stage``. ``ev`` keys (all optional; a missing one fails its check): ``n_dates``, ``t_hac``, ``adjusted_pass`` (bool), ``ic_stability``, ``incremental_share``,
    ``marginal_t``, ``breakeven_bps``, ``turnover_per_year``, ``capacity``, ``prospective_decisions``, ``prospective_e``, ``decay_alarms``, ``owner_signoff`` (bool)."""
    rows = []

    def add(c):
        if c is not None:
            rows.append(c)

    if stage == "research":
        add(_ge("history", "candidate", ev.get("n_dates"), policy.min_dates, "enough dates with an IC"))
        t = ev.get("t_hac")
        add(_ge("t_statistic", "candidate", None if t is None else abs(t), policy.min_abs_t, "HAC t of the mean IC"))
        if policy.require_adjusted:
            a = ev.get("adjusted_pass")
            add(_chk("multiple_testing", "candidate", a, True, None if a is None else bool(a), "survives the correction for the family searched" + (" (evidence missing: counts as not passed)" if a is None else "")))
        add(_ge("ic_stability", "candidate", ev.get("ic_stability"), policy.min_ic_stability, "the IC keeps its sign across blocks of the history"))
        add(_ge("incremental_ic", "candidate", ev.get("incremental_share"), policy.min_incremental_share, "share of the IC left after the existing signals are removed"))
        add(_ge("marginal_t", "candidate", ev.get("marginal_t"), policy.min_marginal_t, "t of the alpha against the existing alphas' returns"))
        be = ev.get("breakeven_bps")
        add(_ge("breakeven_cost", "candidate", be, policy.cost_margin * assumed_cost_bps, f"break-even cost at least {policy.cost_margin:g} x the assumed {assumed_cost_bps:g} bp"))
        add(_le("turnover", "candidate", ev.get("turnover_per_year"), policy.max_turnover_per_year, "one-way turnover per year"))
    elif stage == "candidate":
        add(_ge("prospective_decisions", "paper", ev.get("prospective_decisions"), policy.min_prospective_decisions, "settled PROSPECTIVE decisions on the ledger (replays do not count)"))
        add(_ge("prospective_e", "paper", ev.get("prospective_e"), policy.min_prospective_e, "e-value of the prospective IC process"))
        add(_le("decay_alarms", "paper", ev.get("decay_alarms"), policy.max_decay_alarms, "deterioration alarms"))
    elif stage == "paper":
        add(_ge("prospective_decisions", "live", ev.get("prospective_decisions"), policy.live_min_prospective_decisions, "settled PROSPECTIVE decisions on the ledger"))
        add(_ge("prospective_e", "live", ev.get("prospective_e"), policy.min_prospective_e, "e-value of the prospective IC process"))
        add(_le("decay_alarms", "live", ev.get("decay_alarms"), policy.max_decay_alarms, "deterioration alarms"))
        if planned_capital is not None:
            add(_ge("capacity", "live", ev.get("capacity"), policy.capacity_multiple * planned_capital, f"estimated capacity at least {policy.capacity_multiple:g} x the planned capital"))
        so = ev.get("owner_signoff")
        add(_chk("owner_signoff", "live", so, True, None if so is None else bool(so), "a named owner has signed the promotion" + (" (evidence missing: counts as not passed)" if so is None else "")))
    return rows


def retirement_triggers(ev: dict, policy: Policy, assumed_cost_bps: float, planned_capital: float | None) -> list[dict]:
    """The conditions that retire an alpha; each is reported with whether it fired. A trigger whose evidence is missing does not fire (retirement needs positive evidence)."""
    out = []
    if policy.retire_if_alarm:
        n = ev.get("decay_alarms")
        out.append({"trigger": "deterioration_alarm", "fired": bool(n is not None and n > 0), "value": n, "why": "a deterioration monitor has alarmed"})
    if policy.retire_marginal_t is not None:
        t = ev.get("marginal_t")
        out.append({"trigger": "redundant", "fired": bool(t is not None and np.isfinite(t) and t < policy.retire_marginal_t), "value": t, "why": f"marginal t below {policy.retire_marginal_t:g}: it adds nothing to the others"})
    be = ev.get("breakeven_bps")
    out.append({"trigger": "uneconomic", "fired": bool(be is not None and np.isfinite(be) and be <= policy.retire_breakeven_multiple * assumed_cost_bps), "value": be,
                "why": f"break-even cost at or below {policy.retire_breakeven_multiple:g} x the assumed cost"})
    if policy.retire_prospective_e_against is not None:
        e = ev.get("prospective_e_against")
        out.append({"trigger": "prospective_evidence_against", "fired": bool(e is not None and np.isfinite(e) and e >= policy.retire_prospective_e_against), "value": e, "why": "the prospective IC is shown to be below its reference"})
    if planned_capital is not None and ev.get("capacity") is not None:
        out.append({"trigger": "capacity", "fired": bool(ev["capacity"] < planned_capital), "value": ev.get("capacity"), "why": "estimated capacity below the planned capital"})
    return out


# the logical domain of each evidence field: (lowest, highest, integer-valued); None = unbounded. A value outside it is a typo or an error upstream, never evidence.
EVIDENCE_DOMAIN = {"n_dates": (0, None, True), "t_hac": (None, None, False), "ic_stability": (0.0, 1.0, False), "incremental_share": (None, None, False), "marginal_t": (None, None, False), "breakeven_bps": (None, None, False),
                   "turnover_per_year": (0.0, None, False), "capacity": (0.0, None, False), "prospective_decisions": (0, None, True), "prospective_e": (0.0, None, False), "prospective_e_against": (0.0, None, False),
                   "decay_alarms": (0, None, True)}


def validate_evidence(evidence: dict) -> None:
    """Refuse evidence that is not a finite real number in its logical domain (booleans and strings are not numbers; a share lies in [0, 1]; counts, turnover, capacity and e-values are not negative)."""
    for k, v in evidence.items():
        if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
            continue                                                         # missing evidence: it fails its criterion, it is not an error
        if k in ("adjusted_pass", "owner_signoff"):
            if not isinstance(v, (bool, np.bool_)):
                raise ValueError(f"evidence '{k}' must be true or false")
            continue
        if k not in EVIDENCE_DOMAIN:
            continue
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v):
            raise ValueError(f"evidence '{k}' must be a finite number, got {v!r}")
        lo, hi, integer = EVIDENCE_DOMAIN[k]
        if (lo is not None and v < lo) or (hi is not None and v > hi) or (integer and float(v) != int(v)):
            raise ValueError(f"evidence '{k}' = {v!r} is outside its domain ({'integer ' if integer else ''}{'[' + str(lo) if lo is not None else '(-inf'}, {str(hi) + ']' if hi is not None else 'inf)'}")


def evaluate_stage(stage: str, evidence: dict, policy: Policy = DEFAULT, assumed_cost_bps: float = 5.0, planned_capital: float | None = None) -> dict:
    """The decision for an alpha at ``stage``: ``retire`` if any trigger fired (stages candidate, paper, live), else ``promote`` if every required check passed, else ``hold``. The record includes every
    check and trigger, and a hash of the policy and the evidence."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    validate_evidence(evidence)
    if stage == "retired":
        return {"stage": stage, "decision": "hold", "to_stage": "retired", "checks": [], "triggers": [], "reasons": ["retired alphas stay retired: a re-launch is a new alpha version with its own evidence"], "hash": _hash(policy, evidence, stage, assumed_cost_bps, planned_capital)}
    triggers = [] if stage == "research" else retirement_triggers(evidence, policy, assumed_cost_bps, planned_capital)
    checks = [] if stage == "live" else requirements(stage, evidence, policy, assumed_cost_bps, planned_capital)
    fired = [t for t in triggers if t["fired"]]
    nxt = {"research": "candidate", "candidate": "paper", "paper": "live"}.get(stage)
    if fired:
        decision, to = "retire", "retired"
        reasons = [f"{t['trigger']}: {t['why']} (value {t['value']})" for t in fired]
    elif nxt and checks and all(c["passed"] is True for c in checks):
        decision, to, reasons = "promote", nxt, [f"all {len(checks)} criteria for {nxt} passed"]
    else:
        decision, to = "hold", stage
        bad = [c for c in checks if c["passed"] is not True]
        reasons = [f"{c['criterion']}: {c['status']} ({c['why']})" for c in bad] or ["no criteria apply at this stage"]
    return {"stage": stage, "decision": decision, "to_stage": to, "checks": checks, "triggers": triggers, "reasons": reasons, "assumed_cost_bps": float(assumed_cost_bps),
            "planned_capital": planned_capital, "hash": _hash(policy, evidence, stage, assumed_cost_bps, planned_capital)}


def _hash(policy: Policy, evidence: dict, stage: str, assumed_cost_bps: float = 5.0, planned_capital: float | None = None) -> str:
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o

    body = json.dumps({"policy": clean(asdict(policy)), "evidence": clean(evidence), "stage": stage, "assumed_cost_bps": clean(assumed_cost_bps), "planned_capital": clean(planned_capital)}, sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:20]
