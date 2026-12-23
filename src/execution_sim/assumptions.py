"""The execution-assumption registry and checker (MASTER_SPEC section 19, S19.0.25).

    "Do not assume every signal executes at the close used to generate it; identify which execution assumptions are simulated rather than calibrated."

A backtest or study has a *fill convention* (when and at which price a decision becomes a position) and a set of *friction components* (spread, impact, slippage, latency, queue position, participation,
borrow, financing, ...). Each of them is, for the purposes of this module, one of

* ``calibrated``    estimated from executions or quotes, with the evidence recorded (sample, date, method, error): the rule of ``src/ml/realism.ImpactSpec``;
* ``data``          read from data of the right kind (a recorded bid/ask, a borrow table, a funding history) and not chosen by the researcher;
* ``assumed``       a number or a rule chosen by the researcher: a SIMULATED assumption, listed as such in every report;
* ``not_modelled``  absent: the result does not contain the effect.

The fill conventions are those of ``research.contracts.FILL_CONVENTIONS`` plus ``arrival_price`` (a benchmark that is only a fill rule if one assumes to trade at the decision-time mid with no delay). The one
rule that does not bend: a **same-close fill** (the order that is decided from a close is executed at that close) is an OPTIMISTIC ASSUMPTION, never a realistic execution. It is obtainable only through a
closing auction with an order sent before the cutoff, which needs an explicit information model, and the registry refuses to present it as realistic (:func:`require_realistic`).

The claim ladder that :func:`audit_assumptions` returns (``claim_level``):

``optimistic``    a same-close or arrival-price fill; refused as realistic;
``simplified``    an obtainable fill (next open / next close / a window) with at least one required friction absent;
``modelled``      an obtainable fill with every REQUIRED friction present (assumed or from data): costs are modelled, but some are simulated assumptions;
``calibrated``    as ``modelled`` and every required friction is calibrated or from data.

``realistic_claim_allowed`` is true from ``modelled`` upwards, and even then the report lists every assumed component: "realistic" here means *no known-optimistic convention and all frictions represented*, never
that the numbers are a forecast of live trading.
"""

from __future__ import annotations

from src.utils.timefields import time_fields

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..research.contracts import FILL_CONVENTIONS, ContractError, ExecutionPlan
from src.utils.timeparse import parse_duration

STATUSES = ("calibrated", "data", "assumed", "not_modelled")
REALISM = ("optimistic", "simplified", "modelled")
CLAIM_LEVELS = ("optimistic", "simplified", "modelled", "calibrated")


class ExecutionRealismError(ValueError):
    """A study that is asked to be presented as realistic when its execution assumptions do not support it."""


@time_fields(limits=('min_lag_sessions',), optional_limits=())
@dataclass(frozen=True)
class Convention:
    """One fill convention: when the fill happens, at which price, and whether it can be obtained at all."""

    id: str
    label: str
    fill_time: str
    price: str
    realism: str
    obtainable: bool
    min_lag_sessions: int
    note: str
    plan_convention: str              # the matching ``ExecutionPlan.fill_convention``

    def to_dict(self) -> dict:
        return dict(self.__dict__)


CONVENTIONS: dict[str, Convention] = {c.id: c for c in (
    Convention("same_close_assumed", "Same close (decision close = fill close)", "the close that produced the signal", "that close", "optimistic", False, 0,
               "OPTIMISTIC ASSUMPTION. The signal needs the close it trades at. Obtainable only through a closing auction with an order sent before the cutoff, which requires an explicit intrabar information "
               "model; with a daily bar the order cannot be placed from the information it uses.", "same_close_assumed"),
    Convention("arrival_price", "Arrival price (the mid when the order is decided)", "the instant of the decision", "the mid at the decision, no spread, no delay", "optimistic", False, 0,
               "A BENCHMARK, not a fill: trading at the arrival mid assumes zero latency, zero spread and no impact. Use it to measure implementation shortfall, not as a fill rule.", "same_close_assumed"),
    Convention("next_open", "Next open", "the first session after the decision", "the opening price (auction or first trade)", "simplified", True, 1,
               "Obtainable with an order sent after the decision close. Ignores the opening auction imbalance, the size of the order against the opening volume and the queue.", "next_open"),
    Convention("next_close", "Next close", "the next session's close", "the closing price (a market-on-close order)", "simplified", True, 1,
               "Obtainable with a market-on-close order sent before the cutoff of the next session. The platform default (a lag of one session). Ignores the closing-auction imbalance and the order's size.", "next_close"),
    Convention("vwap_window", "Volume-weighted average price of a window", "a window after the decision", "the window VWAP", "simplified", True, 1,
               "Obtainable on average by a VWAP schedule that follows the volume profile; a fill AT the window VWAP ignores the order's own impact on it and the schedule's tracking error.", "vwap_window"),
    Convention("twap_window", "Time-weighted average price of a window", "a window after the decision", "the window TWAP", "simplified", True, 1,
               "Obtainable on average by equal slices; ignores the order's own impact on the price and the timing risk of a long window.", "twap_window"),
    Convention("limit_queue", "Resting limit order with a modelled queue", "when the market trades through the order's queue position", "the limit price", "modelled", True, 1,
               "Fills only after the queue ahead is consumed; carries a fill probability, adverse selection and the risk of no fill (src/execution_sim/book.py).", "limit_queue"),
)}
assert set(c.plan_convention for c in CONVENTIONS.values()) <= set(FILL_CONVENTIONS)

# component id -> (S19 row, label, what a calibration needs)
COMPONENTS: dict[str, dict] = {
    "spread": {"row": "S19.0.04", "label": "Bid-ask spread", "needs": "recorded bid and ask (or effective spreads from trades and quotes) for the traded instruments and sessions"},
    "impact": {"row": "S19.0.05", "label": "Market impact", "needs": "the platform's own executions (or a metaorder database) with their size, duration, ADV and volatility; a fit with an error estimate"},
    "slippage": {"row": "S19.0.07", "label": "Slippage", "needs": "the platform's fills against the decision or arrival price"},
    "latency": {"row": "S19.0.08", "label": "Latency", "needs": "timestamps of the decision, the order's arrival at the venue and the fill, from a live or paper session"},
    "queue": {"row": "S19.0.09", "label": "Queue position", "needs": "level-3 (order-by-order) or level-2 data with trades, to estimate the position and the fill probability"},
    "participation": {"row": "S19.0.10", "label": "Participation constraint", "needs": "point-in-time volume (before the order); a limit chosen by the risk or compliance policy"},
    "volume_limit": {"row": "S19.0.11", "label": "Volume limit", "needs": "point-in-time average daily volume known before the order"},
    "fees": {"row": "S19.0.04", "label": "Commissions and exchange fees", "needs": "the broker and venue fee schedule"},
    "borrow": {"row": "S19.0.12", "label": "Borrow availability and fee", "needs": "a dated securities-lending table (available shares, fee, recalls)"},
    "financing": {"row": "S19.0.14", "label": "Financing of cash and leverage", "needs": "the broker's rate schedule and the account's cash and margin balances"},
    "margin": {"row": "S19.0.15", "label": "Margin requirements", "needs": "the broker's or exchange's margin schedule for each instrument"},
    "liquidation": {"row": "S19.0.16", "label": "Forced liquidation", "needs": "the broker's or venue's liquidation rule and its price (penalty) schedule"},
    "funding": {"row": "S19.0.17", "label": "Funding rates (perpetuals)", "needs": "the venue's funding history and its schedule"},
    "roll": {"row": "S19.0.18", "label": "Futures rolling", "needs": "the contract chain with expiries, the roll rule and the traded calendar-spread cost"},
    "exercise": {"row": "S19.0.19", "label": "Option exercise and assignment", "needs": "the contract terms, the exercise rule and the assignment process"},
    "settlement": {"row": "S19.0.20", "label": "Settlement cycle", "needs": "the settlement calendar of each market and the dates the rules changed"},
    "corporate_actions": {"row": "S19.0.21", "label": "Corporate actions", "needs": "dated corporate-action records with record/ex/pay dates and the treatment of the terms"},
    "exchange_rules": {"row": "S19.0.22", "label": "Exchange trading rules", "needs": "the venue's tick table, lot sizes, price bands, sessions and short-sale rules, dated"},
    "fx": {"row": "S19.0.23", "label": "Currency conversion", "needs": "timestamped FX rates (not later than the trade) and conversion spreads"},
}

# what a realism claim requires for every study; further components are required by the instrument context
BASE_REQUIRED = ("spread", "impact_or_slippage", "fees", "participation_or_volume")
CONTEXT_REQUIRED = {"has_shorts": ("borrow",), "has_leverage": ("financing", "margin"), "has_futures": ("roll",), "has_options": ("exercise",), "has_perpetuals": ("funding", "liquidation"),
                    "multi_currency": ("fx",), "has_dividends_or_splits": ("corporate_actions",)}
EITHER = {"impact_or_slippage": ("impact", "slippage"), "participation_or_volume": ("participation", "volume_limit")}


@dataclass(frozen=True)
class Setting:
    """One component's status and value."""

    component: str
    status: str
    value: Any = None
    evidence: Mapping | None = None
    note: str = ""

    def effective_status(self) -> tuple[str, str]:
        """The status after the evidence rule. ``calibrated`` needs a sample, a date, a method and an error; ``data`` needs the source and the date (or period) of the data. Every field must be
        MEANINGFUL (a blank, a placeholder such as 'none', 'n/a' or 'TBD', or a non-finite number does not count): otherwise the component is reported as ``assumed``. Evidence that is not a mapping is an
        error."""
        if self.status not in ("calibrated", "data"):
            return self.status, ""
        if self.evidence is not None and not isinstance(self.evidence, Mapping):
            raise ValueError(f"evidence of {self.component!r} must be a mapping with {EVIDENCE_FIELDS[self.status]}")
        ev = self.evidence or {}
        missing = [k for k in EVIDENCE_FIELDS[self.status] if not _meaningful(ev.get(k), k)]
        if missing:
            return "assumed", f"claimed {self.status.replace('data', 'from data')} but the evidence lacks meaningful {missing}: reported as an assumption"
        return self.status, ""


EVIDENCE_FIELDS = {"calibrated": ("sample", "date", "method", "error"), "data": ("source", "date")}
PLACEHOLDERS = {"", "none", "n/a", "na", "nan", "null", "tbd", "todo", "unknown", "-", "--", "?", "x", "xx", "..."}


def _meaningful(v, key: str) -> bool:
    """A usable evidence field: a finite number (``error`` may be 0; ``sample`` must be positive) or a string that is not a placeholder."""
    if v is None or isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return math.isfinite(float(v)) and (float(v) > 0 if key == "sample" else float(v) >= 0 if key == "error" else True)
    if isinstance(v, pd.Timestamp):
        return not pd.isna(v)
    return isinstance(v, str) and v.strip().lower() not in PLACEHOLDERS


def _setting(x) -> Setting:
    if isinstance(x, Setting):
        return x
    if isinstance(x, Mapping):
        return Setting(str(x.get("component", "")), str(x.get("status", "")), x.get("value"), x.get("evidence"), str(x.get("note", "")))
    raise ValueError("a component is a Setting or a mapping with component and status")


def _satisfied(settings: Mapping[str, tuple[str, str]], need: str) -> tuple[bool, bool]:
    """(present, strong) for a required component (``impact_or_slippage`` accepts either); strong = calibrated or from data."""
    names = EITHER.get(need, (need,))
    present = [n for n in names if settings.get(n, ("not_modelled", ""))[0] != "not_modelled"]
    strong = [n for n in present if settings[n][0] in ("calibrated", "data")]
    return bool(present), bool(strong)


@dataclass
class AssumptionReport:
    fill: dict
    lag_sessions: int | None
    components: list
    required: list
    missing_required: list
    uncalibrated_required: list
    simulated_assumptions: list
    calibrated: list
    not_modelled: list
    claim_level: str
    realistic_claim_allowed: bool
    blockers: list
    statement: str
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def audit_assumptions(fill_convention: str, lag_sessions: int | None = None, components: list | None = None, context: Mapping[str, bool] | None = None, data_status: str | None = None) -> AssumptionReport:
    """Classify a study's execution assumptions.

    ``fill_convention`` is one of :data:`CONVENTIONS`; ``lag_sessions`` the number of sessions between the decision and the fill (a lag of 0 under a convention that needs a later fill is an inconsistency
    and is reported as a same-close fill); ``components`` the :class:`Setting` list; ``context`` the flags of :data:`CONTEXT_REQUIRED`; ``data_status`` ``"synthetic"``/``"simulated"`` when the market data
    is not real (the claim is then about machinery, never a market)."""
    if fill_convention not in CONVENTIONS:
        raise ValueError(f"fill_convention must be one of {sorted(CONVENTIONS)}")
    conv = CONVENTIONS[fill_convention]
    warnings: list[str] = []
    effective = fill_convention
    if lag_sessions is not None and (isinstance(lag_sessions, str) or not isinstance(lag_sessions, (int, float, np.integer, np.floating))):
        raise ValueError("lag_sessions must be a number of sessions (or None when it is unknown)")
    if lag_sessions is not None and float(lag_sessions) == float("inf"):
        raise ValueError("lag_sessions must be finite")
    if lag_sessions is not None and float(lag_sessions) != float(lag_sessions):                    # NaN passes every comparison: it is not a lag, so it is read as no lag at all
        warnings.append("lag_sessions is not a number (NaN): read as a lag of 0")
        lag_sessions = 0
    if lag_sessions is not None and lag_sessions < conv.min_lag_sessions:
        effective = "same_close_assumed"
        warnings.append(f"the declared convention {fill_convention!r} needs a lag of at least {conv.min_lag_sessions} session(s) but the lag is {lag_sessions}: treated as a same-close fill")
        conv = CONVENTIONS[effective]
    eff: dict[str, tuple[str, str]] = {}
    rows = []
    for raw in components or []:
        s = _setting(raw)
        if s.component not in COMPONENTS:
            raise ValueError(f"unknown component {s.component!r}; known: {sorted(COMPONENTS)}")
        if s.status not in STATUSES:
            raise ValueError(f"status of {s.component!r} must be one of {STATUSES}")
        status, why = s.effective_status()
        if why:
            warnings.append(f"{s.component}: {why}")
        eff[s.component] = (status, why)
        rows.append({"component": s.component, "row": COMPONENTS[s.component]["row"], "label": COMPONENTS[s.component]["label"], "status": status, "declared_status": s.status, "value": s.value, "note": s.note,
                     "needs_for_calibration": COMPONENTS[s.component]["needs"]})
    for c, meta in COMPONENTS.items():
        if c not in eff:
            eff[c] = ("not_modelled", "")
            rows.append({"component": c, "row": meta["row"], "label": meta["label"], "status": "not_modelled", "declared_status": "not_modelled", "value": None, "note": "not declared", "needs_for_calibration": meta["needs"]})
    required = list(BASE_REQUIRED)
    for flag, comps in CONTEXT_REQUIRED.items():
        if (context or {}).get(flag):
            required += list(comps)
    missing, weak = [], []
    for need in required:
        present, strong = _satisfied(eff, need)
        if not present:
            missing.append(need)
        elif not strong:
            weak.append(need)
    sim = [f"{r['label']}: {'ASSUMED, value ' + str(r['value']) if r['value'] is not None else 'assumed (a modelling choice, no calibration)'}" for r in rows if r["status"] == "assumed"]
    if conv.realism != "modelled":
        sim.append(f"Fill convention: {conv.label} - {conv.note}")
    cal = [r["label"] for r in rows if r["status"] in ("calibrated", "data")]
    nm = [r["label"] for r in rows if r["status"] == "not_modelled"]
    blockers: list[str] = []
    if conv.realism == "optimistic":
        level = "optimistic"
        blockers.append(f"{conv.label} is an optimistic assumption, not an obtainable execution: {conv.note}")
    elif missing:
        level = "simplified"
        blockers.append(f"required frictions are absent: {', '.join(missing)}")
    else:
        level = "calibrated" if not weak else "modelled"
    if data_status and ("synthetic" in data_status.lower() or "simulated" in data_status.lower()):
        warnings.append(f"the market data is {data_status}: the result exercises the execution machinery, not a market")
    allowed = level in ("modelled", "calibrated")
    stmt = {"optimistic": f"NOT REALISTIC: {conv.label} is an optimistic simulation assumption.",
            "simplified": f"SIMPLIFIED: obtainable fills ({conv.label}) but required frictions are missing ({', '.join(missing)}): costs are understated by construction.",
            "modelled": f"MODELLED: obtainable fills ({conv.label}) and every required friction is represented; {len(weak)} required component(s) are simulated assumptions ({', '.join(weak) or 'none'}), not calibrated.",
            "calibrated": f"CALIBRATED: obtainable fills ({conv.label}) and every required friction is calibrated or read from data."}[level]
    return AssumptionReport({**conv.to_dict(), "declared": fill_convention, "effective": effective}, lag_sessions, rows, required, missing, weak, sim, cal, nm, level, allowed, blockers, stmt, warnings)


def require_realistic(report: AssumptionReport | dict, what: str = "this result") -> None:
    """Raise :class:`ExecutionRealismError` unless the report allows a realism claim: the guard to call before a result is labelled realistic."""
    r = report.to_dict() if isinstance(report, AssumptionReport) else report
    if not r.get("realistic_claim_allowed"):
        raise ExecutionRealismError(f"{what} cannot be presented as realistic: {r.get('statement')}")


def presentation_label(report: AssumptionReport | dict) -> str:
    """The one-line label a page or a report must carry next to a result (never 'realistic' for the optimistic level)."""
    r = report.to_dict() if isinstance(report, AssumptionReport) else report
    return {"optimistic": "OPTIMISTIC EXECUTION ASSUMPTION (same-close or arrival fill)", "simplified": "Simplified execution (costs understated)", "modelled": "Modelled execution (assumed frictions, uncalibrated)",
            "calibrated": "Calibrated execution"}[r["claim_level"]]


# ---------------------------------------------------------------------------------------------------------------------------------- readers for the platform's own objects
def _s(component, status, value=None, note="", evidence=None) -> Setting:
    return Setting(component, status, value, evidence, note)


def _RUN_DATA(source: str) -> dict:
    """Evidence for a component the platform object reads from data that was supplied with the run (the object itself, with its own dates, is the provenance)."""
    return {"source": source, "date": "the dates of the run"}


def from_backtest_config(config: Mapping, has_shorts: bool = False, short_carry: bool = False, holding_cost: bool = False) -> AssumptionReport:
    """The vectorised engine (``src/backtest/engine.py``): a lag of ``signal_lag`` sessions and a LINEAR cost per unit of turnover. ``config`` is ``BacktestResult.config`` or the engine's fields."""
    lag = int(config.get("signal_lag", config.get("signal_lag_sessions", 1)))
    conv = "same_close_assumed" if lag == 0 else "next_close"
    bps = config.get("cost_bps")
    comps = [_s("spread", "assumed", f"{bps} bps one way, lumped with commission and impact", "the linear model has no separate spread") if bps else _s("spread", "not_modelled"),
             _s("fees", "assumed", f"{bps} bps (lumped)") if bps else _s("fees", "not_modelled"),
             _s("impact", "not_modelled", None, "a linear cost has no size dependence: capacity is not represented"),
             _s("slippage", "assumed", f"{bps} bps (lumped)") if bps else _s("slippage", "not_modelled"),
             _s("participation", "not_modelled"), _s("volume_limit", "not_modelled"), _s("latency", "not_modelled", None, "the lag is in whole sessions"),
             _s("queue", "not_modelled"), _s("borrow", "data", evidence=_RUN_DATA("the short-carry frame supplied to the engine")) if short_carry else _s("borrow", "not_modelled"), _s("financing", "not_modelled"),
             _s("margin", "not_modelled"), _s("roll", "assumed" if holding_cost else "not_modelled", "yearly holding cost" if holding_cost else None)]
    return audit_assumptions(conv, lag, comps, {"has_shorts": has_shorts})


def from_backtest_engine(engine, has_shorts: bool = False) -> AssumptionReport:
    cfg = {"signal_lag": int(engine.signal_lag), "cost_bps": float(engine.cost_model.cost_bps)}
    return from_backtest_config(cfg, has_shorts, engine.short_carry is not None, bool(engine.holding_cost))


def from_execution_spec(spec, has_volume: bool = True, has_borrow: bool = False, has_shorts: bool = False) -> AssumptionReport:
    """The realistic adapter of the ML pipeline (``src/ml/execution.ExecutionSpec``)."""
    conv = {"next_close": "next_close", "next_open": "next_open", "same_close_auction": "same_close_assumed"}.get(spec.convention, "same_close_assumed")
    imp = spec.impact
    impact_status = "calibrated" if imp.label() == "measured" else "assumed"
    comps = [_s("spread", "assumed", f"{spec.half_spread_bps} bps half spread") if spec.half_spread_bps else _s("spread", "not_modelled"),
             _s("fees", "assumed", f"{spec.commission_bps} bps") if spec.commission_bps else _s("fees", "not_modelled"),
             _s("impact", impact_status, f"square-root, coefficient {imp.coefficient}", evidence=imp.calibration if impact_status == "calibrated" else None) if has_volume else _s("impact", "not_modelled", None, "no volume"),
             _s("slippage", "assumed", f"{spec.slippage_bps} bps") if spec.slippage_bps else _s("slippage", "not_modelled"),
             _s("participation", "assumed", f"{spec.max_participation} of the prior average volume") if (spec.max_participation is not None and has_volume) else _s("participation", "not_modelled"),
             _s("volume_limit", "assumed", f"ADV window {spec.adv_window}") if has_volume else _s("volume_limit", "not_modelled"),
             _s("latency", "assumed", f"{spec.delay} session(s)"), _s("borrow", "data", evidence=_RUN_DATA("the BorrowBook records supplied to the run")) if has_borrow else _s("borrow", "not_modelled"), _s("financing", "assumed", f"cash {spec.cash_rate}, spread {spec.financing_spread}"),
             _s("margin", "not_modelled"), _s("queue", "not_modelled")]
    return audit_assumptions(conv, int(spec.delay), comps, {"has_shorts": has_shorts, "has_leverage": False})


def from_engine_config(config, costs=None, liquidity=None, has_shorts: bool = False, bar_interval: str = "1D") -> AssumptionReport:
    """The event-driven engine (``src/engine/engine.py``), read from its configuration.

    * ``fill_policy = "next_event"``: an order is filled at the first tradeable data event AFTER the decision (on daily bars the next bar's price): ``next_close``, lag 1.
    * ``fill_policy = "latency"``: the order reaches the market ``latency`` after the decision and fills at the market AS THEN KNOWN. On bars of ``bar_interval`` a latency shorter than the interval fills at the
      price already known at the decision (verified by running the engine: latency 0 fills at the decision close), i.e. a SAME-CLOSE fill; a latency of at least one interval reaches the next bar."""
    warnings_: list[str] = []
    if config.fill_policy == "latency":
        try:
            lat, bar = parse_duration(config.latency, "latency"), parse_duration(bar_interval, "bar_interval")
        except Exception as error:
            raise ValueError(f"cannot read latency {config.latency!r} / bar interval {bar_interval!r}: {error}") from None
        if lat < bar:
            conv, lag = "same_close_assumed", 0
            warnings_.append(f"fill_policy 'latency' with latency {config.latency} fills at the price known when the order arrives; on {bar_interval} bars that is the decision close unless the latency reaches the next bar: read as a same-close fill")
        else:
            conv, lag = "next_close", 1
    elif config.fill_policy == "next_event":
        conv, lag = "next_close", 1
    else:
        raise ValueError(f"unknown fill_policy {config.fill_policy!r}")
    comps = [_s("latency", "assumed", f"{config.latency} ({config.fill_policy})"), _s("margin", "assumed" if config.margin_check else "not_modelled"),
             _s("liquidation", "assumed" if config.liquidate else "not_modelled", f"{config.liquidation_penalty_bps} bps penalty"), _s("financing", "assumed" if config.accrue else "not_modelled"),
             _s("roll", "assumed" if config.managed_chains != () else "not_modelled"), _s("exercise", "assumed"), _s("corporate_actions", "assumed"), _s("settlement", "not_modelled")]
    if liquidity is not None and liquidity.max_participation is not None:
        comps.append(_s("participation", "assumed", f"{liquidity.max_participation}"))
        comps.append(_s("volume_limit", "assumed", f"ADV window {liquidity.adv_window}"))
    if costs is not None:
        m = costs.models_for(_Probe())
        comps += [_s("fees", "assumed" if (m["commission"].bps or m["commission"].per_contract or m["commission"].per_order) else "not_modelled"),
                  _s("spread", "assumed" if getattr(m["spread"], "fallback_bps", 0) else "not_modelled"),
                  _s("impact", "assumed" if m["impact"].kind != "none" else "not_modelled"), _s("slippage", "assumed" if getattr(m["slippage"], "bps", 0) else "not_modelled")]
    rep = audit_assumptions(conv, lag, comps, {"has_shorts": has_shorts})
    rep.warnings.extend(warnings_)
    return rep


class _Probe:
    """A stand-in instrument for reading a cost schedule's default models."""

    asset_class = "equity"
    instrument_type = "equity"
    instrument_id = "?"
    kind = "equity"


def from_execution_plan(plan: ExecutionPlan) -> AssumptionReport:
    """An :class:`research.contracts.ExecutionPlan`: the convention comes from the plan; each of its ``assumed_costs`` is read as an assumed component when its name is a known component."""
    reverse = {c.plan_convention: c.id for c in reversed(list(CONVENTIONS.values()))}
    conv = reverse.get(plan.fill_convention, "same_close_assumed")
    lag = 0 if plan.fill_convention == "same_close_assumed" else 1
    comps = [_s(k, "assumed", v) for k, v in dict(plan.assumed_costs).items() if k in COMPONENTS]
    return audit_assumptions(conv, lag, comps)


def plan_from_report(report: AssumptionReport, plan_id: str, decision_id: str, decision_time, first_fill_time, orders=()) -> ExecutionPlan:
    """Build the :class:`ExecutionPlan` of a decision from an audit: the contract's convention, with every simulated assumption of the audit listed in ``simulated_assumptions`` (a same-close fill is therefore
    always declared as the optimistic assumption it is, which the contract itself requires)."""
    conv = report.fill["plan_convention"]
    sims = list(report.simulated_assumptions)
    if conv == "same_close_assumed":
        sims = ["same-close fill: an optimistic simulation assumption (the decision trades at the close that produced it)"] + sims
    costs = {r["component"]: r["value"] for r in report.components if r["status"] != "not_modelled" and r["value"] is not None}
    try:
        return ExecutionPlan(plan_id, decision_id, decision_time, first_fill_time, conv, tuple(orders), costs, tuple(sims))
    except ContractError as error:
        raise ExecutionRealismError(str(error)) from error


def is_finite_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
