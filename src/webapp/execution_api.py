"""Execution and backtesting realism endpoints (MASTER_SPEC section 19): ``src/execution_sim`` plus the platform's own engines audited and checked against closed forms.

``GET  /api/execsim/catalog``        fill conventions, assumption components, every S19 requirement with what was reused and what is new, scenarios and their parameters, caps, references (verified or not), limitations
``POST /api/execsim/audit``          which fill convention and which frictions a study used, which are SIMULATED assumptions, whether it may be called realistic (a same-close fill never may), and the matching ExecutionPlan
``POST /api/execsim/scenario``       a benchmark scenario on the platform's own accounting and engines (engine equivalence, short carry, margin and liquidation, funding, roll, options expiry, corporate actions, FX, partial fills)
``POST /api/execsim/book``           Monte-Carlo studies in the simulated limit order book: passive fill probability and queue, market-order cost under latency, queue estimators against the exact queue (job when long)
``POST /api/execsim/impact``         Almgren-Chriss (exact discrete, optimal vs TWAP, simulated check), Obizhaeva-Wang, Kyle, square-root impact
``POST /api/execsim/shortfall``      implementation shortfall that sums exactly: of fills you supply, or of a simulated parent order in the book (job when long)
``POST /api/execsim/rules``          exchange rules (tick, lot, bands, session, short sale): validate an order, round a price, find the fills of a backtest that could not have happened
``POST /api/execsim/settlement``     settlement date under T+n on a calendar, the cycle in force, settled and unsettled cash
``POST /api/execsim/participation``  participation-rate and volume-limited schedules with partial fills

Sources: ``simulated`` (a generated path or the simulated book: ASSUMPTIONS, not calibrated), ``platform`` (a platform engine's own settings read as they are), ``user_file`` (numbers you type). Nothing here is
calibrated to a market, nothing reads a saved experiment or touches the protected NVDA/MU holdout or ML test/forward segments, and a result is never a claim of alpha.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..assets import common
from ..execution_sim import assumptions as asm
from ..execution_sim import attribution as attr
from ..execution_sim import impact as imp
from ..execution_sim import participation as part
from ..execution_sim import rules as rl
from ..execution_sim import scenarios as scn
from ..execution_sim import settlement as stl
from ..execution_sim import studies as std
from ..execution_sim.book import BookError, Latency, ZIParams
from ..research.contracts import ContractError
from .api import ApiError
from .payload import clean

SYNC_SECONDS, JOB_SECONDS = 6.0, 240.0
PER_UNIT = 2.5e-4                                  # seconds per replication per unit of simulated time (measured about 4x lower: deliberately generous)
CAPS = {"n_rep": 2000, "values": 500, "fills": 500, "trades": 500, "n_paths": 50000, "N": 200, "ow_n": 400, "kyle_n": 2_000_000, "horizon": 200.0, "warmup": 200.0, "latency": 100.0, "quantity": 100000}

ROWS = [
    ("S19.0.01", "Event-driven backtesting", "reuse + new", "src/engine/engine.py (event engine), src/backtest/engine.py (vectorised), src/ml/execution.py (adapter) reused; new: scenarios.engine_equivalence checks all three against each other with frictions off; new: book.py event-driven order book simulator"),
    ("S19.0.02", "Order lifecycle simulation", "reuse + new", "src/ml/realism.OrderBook and src/engine/orders.py reused; new: book.py lifecycle new -> in_flight -> working -> partial -> filled/cancelled/expired/rejected with legal-transition checks"),
    ("S19.0.03", "Partial fills", "reuse + new", "src/engine/execution.simulate_fill and src/ml/realism.fill_with_limits reused; new: partial fills by depth walking and by queue position in book.py, scenario partial_fills"),
    ("S19.0.04", "Bid-ask spreads", "reuse + new", "src/engine/costs.SpreadModel reused; new: attribution.spread_decomposition (effective = realised + impact, exact)"),
    ("S19.0.05", "Market impact", "reuse + new", "src/backtest/impact.py, src/engine/costs.ImpactModel reused (square root); new: impact.py Obizhaeva-Wang, Kyle, Almgren-Chriss exact discrete"),
    ("S19.0.06", "Temporary and permanent impact", "new", "impact.ac_cost / simulate_ac: exact origin-based split checked path by path and by Monte Carlo"),
    ("S19.0.07", "Slippage", "reuse + new", "src/engine/costs.SlippageModel reused; new: attribution.fixed_slippage_price, delay_slippage, benchmark_slippage"),
    ("S19.0.08", "Latency assumptions", "reuse + new", "src/engine fill_policy='latency' reused; new: data, submit and cancel latency with jitter in book.py"),
    ("S19.0.09", "Queue position modelling", "new", "book.py exact queue; QueueTracker estimators (pro_rata / all_ahead / all_behind) compared with the exact queue"),
    ("S19.0.10", "Participation constraints", "reuse + new", "src/engine/costs.LiquidityModel and src/ml/realism.fill_with_limits reused; new: participation.pov_schedule"),
    ("S19.0.11", "Volume limits", "reuse + new", "as .10, with a session ADV limit and a point-in-time basis"),
    ("S19.0.12", "Borrow availability", "reuse", "src/ml/realism.BorrowBook; scenario borrow_availability"),
    ("S19.0.13", "Short-selling costs", "reuse", "src/ledger accrue_borrow; scenario short_carry"),
    ("S19.0.14", "Financing costs", "reuse", "src/ledger accrue_interest; scenario short_carry"),
    ("S19.0.15", "Margin", "reuse", "src/ledger/margin.py MarginModel; scenario margin_liquidation (closed-form margin-call price)"),
    ("S19.0.16", "Liquidation", "reuse", "src/engine/lifecycle.py _liquidate; scenario margin_liquidation"),
    ("S19.0.17", "Funding rates", "reuse", "src/ml/realism.funding_payment, src/ledger; scenario perp_funding"),
    ("S19.0.18", "Futures rolling", "reuse", "src/ml/realism.roll_events, src/instruments/futures.py; scenario futures_roll"),
    ("S19.0.19", "Options expiry and exercise", "reuse (partial)", "ledger settlement checked by scenario option_expiry; exercise/assignment workflows of src/engine/lifecycle.py are covered by tests/test_lifecycle.py, not re-verified here"),
    ("S19.0.20", "Settlement", "new", "settlement.py: T+n on a calendar, effective-dated cycles, settled + unsettled = trade-date cash, cash-account buying power"),
    ("S19.0.21", "Corporate actions", "reuse", "src/ml/realism.apply_action, src/research/datalayer.adjust_prices; scenario corporate_actions"),
    ("S19.0.22", "Exchange-specific trading rules", "new", "rules.py: tick tables, lots, bands, sessions, short-sale rule; check_fills on a backtest's fills"),
    ("S19.0.23", "Multi-currency accounting", "reuse", "src/ledger CurrencyConverter; scenario multi_currency"),
    ("S19.0.24", "Execution quality attribution", "new", "attribution.implementation_shortfall: five parts that sum exactly"),
    ("S19.0.25", "Execution assumptions simulated vs calibrated", "new", "assumptions.py registry and checker; connects to research.contracts.ExecutionPlan"),
]
REFERENCES = {
    "almgren_chriss": {"ref": "Almgren, R. and Chriss, N. Optimal execution of portfolio transactions, Journal of Risk 3(2):5-39 (working paper 2000; DOI 10.21314/JOR.2001.041)", "status": "verified (bibliographic record by search); the formulas are re-derived and checked here, the paper's own numbers are not reproduced"},
    "obizhaeva_wang": {"ref": "Obizhaeva, A. and Wang, J. Optimal trading strategy and supply/demand dynamics, Journal of Financial Markets 16(1):1-32 (2013)", "status": "verified (bibliographic record by search); the cost of a schedule and the optimum are derived from the block-book model and checked numerically, not read from the paper"},
    "kyle": {"ref": "Kyle, A. Continuous auctions and insider trading, Econometrica 53(6):1315-1335 (1985)", "status": "verified (bibliographic record by search; some listings give the last page as 1336); lambda = sigma_v / (2 sigma_u) of the one-period model checked by simulation"},
    "perold": {"ref": "Perold, A. The implementation shortfall: paper versus reality, Journal of Portfolio Management 14(3):4-9 (1988)", "status": "verified (bibliographic record by search; full text not read)"},
    "zero_intelligence": {"ref": "Smith, Farmer, Gillemot, Krishnamurthy (2003) Quantitative Finance 3(6):481-514; Cont, Stoikov, Talreja (2010) Operations Research 58(3):549-563, DOI 10.1287/opre.1090.0780", "status": "verified (bibliographic records by search); the rates are those of src/microstructure/lob.py, not re-derived"},
    "sec_settlement": {"ref": "SEC Rule 15c6-1 amendments: T+2 compliance date 2017-09-05, T+1 compliance date 2024-05-28", "status": "verified by search of SEC sources"},
    "reg_nms_612": {"ref": "Regulation NMS Rule 612 base minimum pricing increments (0.01 at or above 1.00, 0.0001 below)", "status": "verified by search (the 2024 half-cent amendment is NOT included)"},
    "sqrt_law": {"ref": "the square-root impact law (price concession proportional to sigma sqrt(Q/V))", "status": "NOT verified here (an empirical regularity used with an assumed coefficient)"},
}
LIMITATIONS = [
    "Everything simulated is a zero-intelligence flow with fixed rates: no one reacts to our orders, there is no information, so adverse selection and permanent impact are absent by construction and passive fills look better than in a real market.",
    "No impact, spread, latency, queue or fee parameter is calibrated to the platform's own executions or to any market; each is an ASSUMED value and is listed as such by the audit.",
    "The platform ships no securities-lending, funding or order-by-order data: borrow, funding and queue estimators are demonstrated on typed or simulated inputs.",
    "Exchange-rule templates are illustrative; only the base US tick increments and the US settlement cycle dates were checked against a source.",
    "Option exercise and assignment workflows of the event engine are not re-verified here (ledger settlement arithmetic is).",
]
SCENARIO_PARAMS = {
    "engine_equivalence": {"n": ("int", 30, 250, 60), "seed": ("int", 0, 10 ** 6, 3), "kind": ("choice", ("long_only", "long_short"), "long_short"), "cost_bps": ("float", 0.0, 50.0, 0.0), "hold": ("int", 1, 10, 3)},
    "partial_fills": {"want": ("int", 1, 1000, 120), "side": ("choice", (1, -1), 1)},
    "borrow_availability": {"available": ("float", 0.0, 1e7, 600.0), "wanted": ("float", 1.0, 1e7, 1000.0), "existing_short": ("float", 0.0, 1e7, 100.0)},
    "short_carry": {"quantity": ("float", 1.0, 1e5, 1000.0), "p0": ("float", 1.0, 1e4, 50.0), "vol": ("float", 0.0, 0.1, 0.015), "days": ("int", 2, 500, 60), "borrow_fee": ("float", 0.0, 1.0, 0.02), "deposit_rate": ("float", 0.0, 0.5, 0.03), "seed": ("int", 0, 10 ** 6, 0)},
    "margin_liquidation": {"leverage": ("float", 1.2, 1.99, 1.9), "drift": ("float", -0.1, 0.01, -0.02), "days": ("int", 10, 120, 30)},
    "perp_funding": {"rate": ("float", -0.01, 0.01, 0.0003), "days": ("int", 2, 200, 8), "quantity": ("float", 0.1, 1e4, 10.0), "seed": ("int", 0, 10 ** 6, 1)},
    "futures_roll": {"spread_pts": ("float", -200.0, 200.0, 45.0), "contracts": ("float", 1.0, 100.0, 3.0), "fee": ("float", 0.0, 50.0, 4.5), "far_move": ("float", -100.0, 100.0, 10.0)},
    "option_expiry": {"spot": ("float", 1.0, 1000.0, 108.0), "lots_itm": ("float", 1.0, 100.0, 2.0), "lots_otm": ("float", 1.0, 100.0, 3.0)},
    "corporate_actions": {"split_ratio": ("float", 1.5, 10.0, 2.0), "dividend": ("float", 0.0, 5.0, 0.8), "seed": ("int", 0, 10 ** 6, 3)},
    "multi_currency": {"fx1": ("float", 0.2, 5.0, 1.21), "p1": ("float", 1.0, 1000.0, 105.0)},
}


def _num(body: dict, key: str, default, lo: float, hi: float, integer: bool = False, nullable: bool = False):
    """A strictly typed JSON number in ``[lo, hi]``: booleans and strings are not numbers; an explicit null is refused unless the setting is nullable."""
    raw = body.get(key, default)
    if raw is None:
        if nullable:
            return None
        raise ApiError(f"{key} must be a number, not null")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ApiError(f"{key} must be a number")
    v = float(raw)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ApiError(f"{key} must be between {lo:g} and {hi:g}")
    if integer and v != int(v):
        raise ApiError(f"{key} must be a whole number")
    return int(v) if integer else v


def _bool(body: dict, key: str, default: bool = False) -> bool:
    v = body.get(key, default)
    if isinstance(v, bool):
        return v
    raise ApiError(f"{key} must be true or false")


def _choice(body: dict, key: str, options, default):
    v = body.get(key, default)
    if isinstance(v, bool) or v not in options:
        raise ApiError(f"{key} must be one of {list(options)}")
    return v


def _str(body: dict, key: str, default: str | None = None, maxlen: int = 200) -> str | None:
    v = body.get(key, default)
    if v is None and default is None:
        return None
    if not isinstance(v, str) or not v or len(v) > maxlen:
        raise ApiError(f"{key} must be a non-empty string of at most {maxlen} characters")
    return v


def _only(body, allowed: set, path: str) -> None:
    if not isinstance(body, dict):
        raise ApiError(f"{path} takes a JSON object")
    extra = set(body) - allowed
    if extra:
        raise ApiError(f"{path} has no setting {sorted(extra)[0]!r}; it takes {sorted(allowed)}")


def _list(body: dict, key: str, maxlen: int, minlen: int = 1) -> list:
    v = body.get(key)
    if not isinstance(v, list) or not minlen <= len(v) <= maxlen:
        raise ApiError(f"{key} must be a list of {minlen} to {maxlen} items")
    return v


def _numbers(items: list, name: str, positive: bool = False) -> list[float]:
    out = []
    for x in items:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or (positive and not float(x) > 0):
            raise ApiError(f"{name} must hold finite {'positive ' if positive else ''}numbers")
        out.append(float(x))
    return out


def _ts(value, key: str) -> pd.Timestamp:
    if not isinstance(value, str):
        raise ApiError(f"{key} must be a date or timestamp string")
    try:
        t = pd.Timestamp(value)
    except Exception:
        raise ApiError(f"{key} is not a date: {value!r}") from None
    if pd.isna(t) or t.year < 1900 or t.year > 2200:
        raise ApiError(f"{key} is not a date in 1900-2200")
    return t.tz_convert(None) if t.tzinfo is not None else t


class ExecutionApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/execsim/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {"/api/execsim/" + n: self._route(n) for n in ("audit", "scenario", "book", "impact", "shortfall", "rules", "settlement", "participation")}

    # ------------------------------------------------------------------------------------------------------------------------------ plumbing
    def _route(self, name: str):
        run = getattr(self, "_run_" + name)
        est = getattr(self, "_est_" + name, None)

        def route(body):
            try:
                if not isinstance(body, dict):
                    raise ApiError(f"/api/execsim/{name} takes a JSON object")
                if est is None:
                    return run(body)
                seconds = est(body)
                if seconds > JOB_SECONDS:
                    raise ApiError(f"that request would take about {seconds:.0f} s (limit {JOB_SECONDS:.0f} s): use fewer replications or a shorter horizon")
                if seconds <= SYNC_SECONDS:
                    return run(body)
                return self.app.submit_task(f"execsim: {name} (~{seconds:.0f} s)", lambda progress: run(body))
            except ApiError:
                raise
            except (ValueError, KeyError, TypeError, ContractError, BookError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError) as error:
                raise ApiError(str(error)) from None
        return route

    @staticmethod
    def _env(kind: str, data: dict, source: str, warnings=None, notes=None) -> dict:
        return clean(common.envelope(kind, data, {"result": source}, warnings, None, notes))

    # ------------------------------------------------------------------------------------------------------------------------------ catalog
    def catalog(self, query=None) -> dict:
        data = {"conventions": [c.to_dict() for c in asm.CONVENTIONS.values()], "components": [{"id": k, **v} for k, v in asm.COMPONENTS.items()], "statuses": list(asm.STATUSES), "claim_levels": list(asm.CLAIM_LEVELS),
                "required": {"base": list(asm.BASE_REQUIRED), "context": {k: list(v) for k, v in asm.CONTEXT_REQUIRED.items()}},
                "rows": [{"id": i, "label": l, "provenance": p, "where": w} for i, l, p, w in ROWS],
                "scenarios": {k: {p: {"type": s[0], "range": list(s[1:3]) if s[0] in ("int", "float") else list(s[1]), "default": s[-1]} for p, s in v.items()} for k, v in SCENARIO_PARAMS.items()},
                "rules_templates": {k: rl.describe(v) for k, v in rl.TEMPLATES.items()}, "settlement_cycles": {k: {"cycle": [list(x) for x in v], "source": stl.SOURCES[k]} for k, v in stl.CYCLES.items()},
                "studies": ["passive", "market", "latency", "queue", "parent"], "limits": {**CAPS, "sync_seconds": SYNC_SECONDS, "job_seconds": JOB_SECONDS},
                "references": REFERENCES, "limitations": LIMITATIONS}
        return self._env("execsim_catalog", data, "platform", None, ["A same-close fill is an OPTIMISTIC assumption and is refused as realistic; a realistic claim also needs every required friction.",
                                                                    "Every simulated number is labelled SIMULATED and carries its seed.", "Results are mechanical costs in a model, not predictions and not claims of alpha."])

    # ------------------------------------------------------------------------------------------------------------------------------ audit
    def _run_audit(self, body: dict) -> dict:
        _only(body, {"source", "fill_convention", "lag_sessions", "components", "context", "data_status", "signal_lag", "cost_bps", "has_shorts", "convention", "delay", "half_spread_bps", "commission_bps", "slippage_bps",
                     "max_participation", "has_volume", "impact_coefficient", "max_participation_engine", "impact_kind", "liquidity", "fill_policy", "latency", "bar_interval"}, "/api/execsim/audit")
        src = _choice(body, "source", ("declared", "vectorized", "adapter", "event_engine"), "declared")
        data_status = body.get("data_status")
        if data_status is not None and (not isinstance(data_status, str) or len(data_status) > 80):
            raise ApiError("data_status must be a short string")
        shorts = _bool(body, "has_shorts", False)
        if src == "declared":
            conv = _choice(body, "fill_convention", tuple(asm.CONVENTIONS), "next_close")
            lag = _num(body, "lag_sessions", 1, 0, 50, integer=True, nullable=True)
            comps = []
            raw_components = body.get("components", [])
            if not isinstance(raw_components, list) or len(raw_components) > 40:
                raise ApiError("components must be a list of at most 40 objects")
            for c in raw_components:
                if not isinstance(c, dict) or set(c) - {"component", "status", "value", "evidence", "note"}:
                    raise ApiError("each component is an object with component, status, value, evidence, note")
                if c.get("evidence") is not None and not isinstance(c["evidence"], dict):
                    raise ApiError("evidence must be an object")
                comps.append(asm.Setting(str(c.get("component")), str(c.get("status")), c.get("value") if isinstance(c.get("value"), (int, float, str, type(None))) else None, c.get("evidence"), str(c.get("note", ""))[:200]))
            ctx = body.get("context", {})
            if not isinstance(ctx, dict) or set(ctx) - set(asm.CONTEXT_REQUIRED) or any(not isinstance(v, bool) for v in ctx.values()):
                raise ApiError(f"context is an object of true/false flags: {sorted(asm.CONTEXT_REQUIRED)}")
            rep = asm.audit_assumptions(conv, lag, comps, ctx, data_status)
            origin = "user_file"
        elif src == "vectorized":
            rep = asm.from_backtest_config({"signal_lag": _num(body, "signal_lag", 1, 0, 20, integer=True), "cost_bps": _num(body, "cost_bps", 10.0, 0.0, 1000.0)}, shorts)
            origin = "platform"
        elif src == "adapter":
            from ..ml import execution as ex
            from ..ml import realism as rz
            mp = _num(body, "max_participation", 0.1, 1e-4, 1.0, nullable=True)
            spec = ex.ExecutionSpec(convention=_choice(body, "convention", ("next_close", "next_open", "same_close_auction"), "next_close"), delay=_num(body, "delay", 1, 0, 20, integer=True), max_participation=mp,
                                    half_spread_bps=_num(body, "half_spread_bps", 2.0, 0.0, 1000.0), commission_bps=_num(body, "commission_bps", 1.0, 0.0, 1000.0), slippage_bps=_num(body, "slippage_bps", 1.0, 0.0, 1000.0),
                                    impact=rz.ImpactSpec(coefficient=_num(body, "impact_coefficient", 0.5, 0.0, 10.0)))
            rep = asm.from_execution_spec(spec, has_volume=_bool(body, "has_volume", True), has_shorts=shorts)
            origin = "platform"
        else:
            from ..engine import CommissionModel, CostSchedule, EngineConfig, LiquidityModel, SlippageModel, SpreadModel
            from ..engine.costs import ImpactModel
            mp = _num(body, "max_participation_engine", None, 1e-4, 1.0, nullable=True)
            costs = CostSchedule().set("equity", commission=CommissionModel(bps=_num(body, "commission_bps", 0.0, 0.0, 1000.0)), spread=SpreadModel(fallback_bps=_num(body, "half_spread_bps", 1.0, 0.0, 1000.0)),
                                       slippage=SlippageModel(bps=_num(body, "slippage_bps", 0.0, 0.0, 1000.0)), impact=ImpactModel(kind=_choice(body, "impact_kind", ("none", "sqrt", "linear"), "none")))
            cfg = EngineConfig(fill_policy=_choice(body, "fill_policy", ("next_event", "latency"), "next_event"), latency=_str(body, "latency", "0s", 20))
            rep = asm.from_engine_config(cfg, costs, LiquidityModel(max_participation=mp), shorts, bar_interval=_str(body, "bar_interval", "1D", 20))
            origin = "platform"
        r = rep.to_dict()
        warnings = r.pop("warnings")
        plan = None
        try:
            d = pd.Timestamp("2024-03-01 16:00")
            p = asm.plan_from_report(rep, "audit-preview", "audit-preview", d, d if rep.fill["effective"] in ("same_close_assumed", "arrival_price") else d + pd.Timedelta(days=3))
            plan = {"fill_convention": p.fill_convention, "simulated_assumptions": list(p.simulated_assumptions), "assumed_costs": dict(p.assumed_costs)}
        except asm.ExecutionRealismError as error:
            plan = {"error": str(error)}
        refused = False
        try:
            asm.require_realistic(rep, "this study")
        except asm.ExecutionRealismError:
            refused = True
        return self._env("execsim_audit", {**r, "label": asm.presentation_label(rep), "refused_as_realistic": refused, "plan_preview": plan}, origin,
                         warnings, ["a lag of 0 under a convention that needs a later fill is read as a same-close fill", "the claim ladder: optimistic < simplified < modelled < calibrated"])

    # ------------------------------------------------------------------------------------------------------------------------------ scenario
    def _run_scenario(self, body: dict) -> dict:
        _only(body, {"name", "params"}, "/api/execsim/scenario")
        name = _choice(body, "name", tuple(scn.SCENARIOS), "engine_equivalence")
        raw = body.get("params", {})
        if not isinstance(raw, dict):
            raise ApiError("params must be an object")
        spec = SCENARIO_PARAMS[name]
        extra = set(raw) - set(spec)
        if extra:
            raise ApiError(f"scenario {name} has no parameter {sorted(extra)[0]!r}; it takes {sorted(spec)}")
        kw = {}
        for k, s in spec.items():
            if k not in raw:
                continue
            if s[0] == "choice":
                kw[k] = _choice(raw, k, s[1], s[2])
            else:
                kw[k] = _num(raw, k, s[3], s[1], s[2], integer=s[0] == "int")
        res = scn.SCENARIOS[name](**kw)
        warnings = [] if res["ok"] else ["at least one check FAILED: read the table; a failing check is a finding, not an error of the page"]
        return self._env("execsim_scenario", res, "simulated", warnings, ["each check compares what the platform's component booked with a closed form derived from the inputs", "the inputs are simulated or typed: no claim about any market"])

    # ------------------------------------------------------------------------------------------------------------------------------ the book
    def _latency(self, body: dict) -> Latency:
        return Latency(data=_num(body, "latency_data", 0.0, 0.0, CAPS["latency"]), submit=_num(body, "latency_submit", 0.0, 0.0, CAPS["latency"]), cancel=_num(body, "latency_cancel", 0.0, 0.0, CAPS["latency"]),
                       jitter=_num(body, "latency_jitter", 0.0, 0.0, 20.0))

    def _zi(self, body: dict) -> ZIParams:
        return ZIParams(lam0=_num(body, "lam0", 1.0, 0.05, 10.0), alpha=_num(body, "alpha", 0.6, 0.0, 3.0), theta=_num(body, "theta", 0.05, 0.0, 1.0), mu=_num(body, "mu", 0.5, 0.01, 5.0),
                        market_size=_num(body, "market_size", 1, 1, 20, integer=True), limit_size=_num(body, "limit_size", 1, 1, 20, integer=True))

    BOOK_KEYS = {"study", "n_rep", "horizon", "size", "warmup", "seed", "delta", "latencies", "interval", "n_slices", "quantity", "side", "fee_per_unit", "latency_data", "latency_submit", "latency_cancel", "latency_jitter",
                 "lam0", "alpha", "theta", "mu", "market_size", "limit_size"}

    def _est_book(self, body: dict) -> float:
        _only(body, self.BOOK_KEYS, "/api/execsim/book")
        study = _choice(body, "study", ("passive", "market", "latency", "queue", "parent"), "passive")
        n = _num(body, "n_rep", 200, 5, CAPS["n_rep"], integer=True)
        warm = _num(body, "warmup", 50.0, 10.0, CAPS["warmup"])
        horizon = _num(body, "horizon", 20.0, 1.0, CAPS["horizon"])
        lat = max(_num(body, "latency_data", 0.0, 0.0, CAPS["latency"]), _num(body, "latency_submit", 0.0, 0.0, CAPS["latency"]))
        if study == "latency":
            ls = body.get("latencies", [0.0, 5.0, 20.0, 60.0])
            if not isinstance(ls, list) or not 1 <= len(ls) <= 8 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= CAPS["latency"] for x in ls):
                raise ApiError(f"latencies must be 1 to 8 numbers between 0 and {CAPS['latency']:g}")
            return sum(n * (warm + 2 * float(x) + 5) * PER_UNIT for x in ls)
        if study == "parent":
            span = _num(body, "n_slices", 6, 1, 50, integer=True) * _num(body, "interval", 5.0, 0.5, 50.0)
            return n * (warm + span + 2 * lat + 5) * PER_UNIT
        if study == "queue":
            return n * (warm + 8.0) * PER_UNIT * 1.5
        return n * (warm + (horizon if study == "passive" else 0.0) + 2 * lat + 8) * PER_UNIT

    def _run_book(self, body: dict) -> dict:
        _only(body, self.BOOK_KEYS, "/api/execsim/book")
        study = _choice(body, "study", ("passive", "market", "latency", "queue", "parent"), "passive")
        n = _num(body, "n_rep", 200, 5, CAPS["n_rep"], integer=True)
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        warm = _num(body, "warmup", 50.0, 10.0, CAPS["warmup"])
        lat, zi = self._latency(body), self._zi(body)
        size = _num(body, "size", 1 if study == "passive" else 5, 1, 200, integer=True)
        side = _choice(body, "side", (1, -1), 1)
        if study == "passive":
            res = std.passive_fill_study(n, _num(body, "horizon", 20.0, 1.0, CAPS["horizon"]), size, lat, zi, warm, seed, _num(body, "delta", 5.0, 0.5, 100.0))
        elif study == "market":
            res = std.market_order_study(n, size, side, lat, zi, warm, seed)
        elif study == "latency":
            res = {"sweep": std.latency_sweep([float(x) for x in body.get("latencies", [0.0, 5.0, 20.0, 60.0])], n, size, seed, zi), "label": "SIMULATED: data and submit latency set to the value; zero-intelligence flow"}
        elif study == "queue":
            res = std.queue_estimator_study(n, _num(body, "horizon", 8.0, 1.0, CAPS["horizon"]), zi, warm, seed)
        else:
            q = _num(body, "quantity", 60, 1, 5000, integer=True)
            k = _num(body, "n_slices", 6, 1, 50, integer=True)
            if q < k:
                raise ApiError("quantity must be at least the number of slices")
            res = std.parent_order_study(n, q, k, _num(body, "interval", 5.0, 0.5, 50.0), side, lat, zi, warm, seed, _num(body, "fee_per_unit", 0.0, 0.0, 10.0))
            res["units"] = "ticks x units traded; divide by the quantity for ticks per unit"
        return self._env("execsim_book", {"study": study, "result": res, "flow": {"K": zi.K, "lam0": zi.lam0, "alpha": zi.alpha, "theta": zi.theta, "mu": zi.mu}, "latency": lat.__dict__},
                         "simulated", ["the flow is exogenous and uninformed: nothing reacts to our orders, so adverse selection and permanent impact are absent"],
                         ["time is in the flow's units (about 12 book events per unit)", "every number carries its seed and a normal or Wilson interval"])

    # ------------------------------------------------------------------------------------------------------------------------------ impact
    IMPACT_KEYS = {"model", "X", "T", "N", "sigma", "gamma", "eta", "eps", "lam", "n_paths", "seed", "q", "rho", "n", "sigma_v", "sigma_u", "quantity", "adv", "sigma_daily", "Y"}

    def _est_impact(self, body: dict) -> float:
        _only(body, self.IMPACT_KEYS, "/api/execsim/impact")
        m = _choice(body, "model", ("ac", "ow", "kyle", "sqrt"), "ac")
        if m == "ac":
            return 2e-6 * _num(body, "n_paths", 20000, 1000, CAPS["n_paths"], integer=True) * _num(body, "N", 20, 2, CAPS["N"], integer=True) + 0.05
        if m == "ow":
            return 1e-8 * _num(body, "n", 200, 2, CAPS["ow_n"], integer=True) ** 3 + 0.05
        if m == "kyle":
            return 1e-6 * _num(body, "n", 200000, 1000, CAPS["kyle_n"], integer=True) + 0.05
        return 0.01

    def _run_impact(self, body: dict) -> dict:
        _only(body, self.IMPACT_KEYS, "/api/execsim/impact")
        m = _choice(body, "model", ("ac", "ow", "kyle", "sqrt"), "ac")
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if m == "ac":
            p = imp.ACParams(X=_num(body, "X", 1e5, 1.0, 1e9), T=_num(body, "T", 5.0, 0.01, 1e3), N=_num(body, "N", 20, 2, CAPS["N"], integer=True), sigma=_num(body, "sigma", 0.3, 0.0, 1e3),
                             gamma=_num(body, "gamma", 2.5e-7, 0.0, 10.0), eta=_num(body, "eta", 2.5e-6, 1e-12, 100.0), eps=_num(body, "eps", 0.0625, 0.0, 100.0), lam=_num(body, "lam", 1e-6, 0.0, 10.0))
            xo, xn, xt = imp.ac_optimal(p), imp.ac_optimal_numeric(p), imp.twap(p)
            sims = {}
            n_paths = _num(body, "n_paths", 20000, 1000, CAPS["n_paths"], integer=True)
            for name, x in (("optimal", xo), ("twap", xt)):
                s = imp.simulate_ac(p, x, n_paths, seed)
                c = imp.ac_cost(p, x)
                sims[name] = {"holdings": x, "trades": imp.ac_trades(x), "exact": c, "simulated_mean": s["mean"], "simulated_se": s["se"], "simulated_std": s["std"], "z": (s["mean"] - c["expected_cost"]) / s["se"] if s["se"] > 0 else 0.0,
                              "pathwise_identity_gap": s["identity_gap"], "simulated_parts": {"noise": float(s["noise"].mean()), "permanent": float(s["permanent"].mean()), "temporary": float(s["temporary"].mean())}}
            data = {"model": "ac", "schedules": sims, "kappa": imp.ac_kappa(p), "eta_tilde": p.eta_tilde, "closed_form_vs_linear_solve_max_gap": float(np.abs(xo - xn).max() / p.X), "units": "price x shares",
                    "assumptions": ["linear permanent impact gamma, temporary impact eps + eta n/tau, arithmetic Brownian price, sale program (a buy mirrors it)", "parameters are ASSUMED, not calibrated"]}
        elif m == "ow":
            n = _num(body, "n", 200, 2, CAPS["ow_n"], integer=True)
            r = imp.ow_optimal(_num(body, "X", 1e5, 1.0, 1e9), _num(body, "T", 1.0, 0.001, 1e3), n, _num(body, "q", 1e6, 1.0, 1e12), _num(body, "rho", 5.0, 0.0, 1e3))
            t = r["times"]
            even = np.full(n + 1, _num(body, "X", 1e5, 1.0, 1e9) / (n + 1))
            data = {"model": "ow", "times": t, "optimal_shares": r["shares"], "cost": r["cost"], "continuous": r["continuous"], "cost_even_slices": imp.ow_cost(t, even, _num(body, "q", 1e6, 1.0, 1e12), _num(body, "rho", 5.0, 0.0, 1e3)),
                    "cost_single_block": imp.ow_cost([0.0], [_num(body, "X", 1e5, 1.0, 1e9)], _num(body, "q", 1e6, 1.0, 1e12), 0.0), "assumptions": ["block-shaped book of depth q, exponential resilience rho, no permanent impact, risk neutral", "the optimum is the minimiser of a quadratic form (checked against the continuous-time closed form)"]}
        elif m == "kyle":
            r = imp.simulate_kyle(_num(body, "sigma_v", 1.0, 0.01, 100.0), _num(body, "sigma_u", 2.0, 0.01, 100.0), _num(body, "n", 200000, 1000, CAPS["kyle_n"], integer=True), seed)
            data = {"model": "kyle", **r, "assumptions": ["one-period Kyle (1985) equilibrium with Gaussian value and noise trading"]}
        else:
            bps = imp.sqrt_impact_bps(_num(body, "quantity", 10000, 0.0, 1e12), _num(body, "adv", 1e6, 1.0, 1e15), _num(body, "sigma_daily", 0.02, 0.0, 1.0), _num(body, "Y", 0.5, 0.0, 10.0))
            data = {"model": "sqrt", "impact_bps": bps, "assumptions": ["Y is an ASSUMED order-one coefficient, not calibrated", "quantity and ADV in the same unit"]}
        return self._env("execsim_impact", data, "simulated", [], ["exact closed forms are checked against an independent linear solve and a Monte Carlo with its standard error"])

    # ------------------------------------------------------------------------------------------------------------------------------ shortfall
    SHORTFALL_KEYS = {"mode", "side", "quantity", "decision_price", "arrival_price", "end_price", "fees", "fills"} | BOOK_KEYS

    def _est_shortfall(self, body: dict) -> float:
        _only(body, self.SHORTFALL_KEYS, "/api/execsim/shortfall")
        if _choice(body, "mode", ("fills", "simulate"), "fills") == "fills":
            return 0.01
        return self._est_book({**{k: v for k, v in body.items() if k != "mode"}, "study": "parent"})

    def _run_shortfall(self, body: dict) -> dict:
        _only(body, self.SHORTFALL_KEYS, "/api/execsim/shortfall")
        mode = _choice(body, "mode", ("fills", "simulate"), "fills")
        if mode == "simulate":
            r = self._run_book({**{k: v for k, v in body.items() if k not in ("mode",)}, "study": "parent"})
            r["kind"] = "execsim_shortfall"
            return r
        side = _choice(body, "side", (1, -1), 1)
        fills = _list(body, "fills", CAPS["fills"], 0)
        for f in fills:
            if not isinstance(f, dict) or set(f) - {"size", "price", "mid"}:
                raise ApiError("each fill is an object with size, price and mid")
        sizes = _numbers([f.get("size") for f in fills], "fill sizes", True)
        prices = _numbers([f.get("price") for f in fills], "fill prices", True)
        mids = _numbers([f.get("mid") for f in fills], "fill mids", True)
        o = attr.ParentOrder(side, _num(body, "quantity", 100.0, 1e-9, 1e12), _num(body, "decision_price", 100.0, 1e-9, 1e9), _num(body, "arrival_price", 100.0, 1e-9, 1e9), _num(body, "end_price", 100.0, 1e-9, 1e9), _num(body, "fees", 0.0, 0.0, 1e12))
        res = attr.implementation_shortfall(o, sizes, prices, mids)
        bench = attr.benchmark_slippage(side, sizes, prices, o.arrival_price) if sizes else None
        return self._env("execsim_shortfall", {"mode": "fills", **res, "arrival_slippage": bench, "units": "currency (price x quantity); a positive number is a COST"}, "user_file", [],
                         ["the five parts add to the total exactly (the gap is rounding)", "the market-move part contains the price drift and the order's own impact and cannot be separated without a counterfactual"])

    # ------------------------------------------------------------------------------------------------------------------------------ rules
    def _run_rules(self, body: dict) -> dict:
        _only(body, {"template", "rules", "order", "fills", "round"}, "/api/execsim/rules")
        if "rules" in body and body["rules"] is not None:
            r = body["rules"]
            _only(r, {"name", "tick_table", "lot_size", "min_notional", "max_order_size", "band_pct", "band_action", "calendar", "short_sale"}, "rules")
            table = _list(r, "tick_table", 12)
            tt = tuple((_numbers([row[0]], "tick price")[0], _numbers([row[1]], "tick", True)[0]) for row in table if isinstance(row, list) and len(row) == 2)
            if len(tt) != len(table):
                raise ApiError("tick_table is a list of [price_from, tick] pairs")
            rules = rl.ExchangeRules(_str(r, "name", "custom", 80), rl.TickRule(tt), _num(r, "lot_size", 1.0, 1e-9, 1e9), _num(r, "min_notional", 0.0, 0.0, 1e12), _num(r, "max_order_size", None, 1e-9, 1e12, nullable=True),
                                     _num(r, "band_pct", None, 0.001, 0.99, nullable=True), _choice(r, "band_action", ("reject", "clamp"), "reject"), _choice(r, "calendar", ("WEEKDAY", "US", "TARGET", "GBLO", "24x7"), "WEEKDAY"),
                                     _choice(r, "short_sale", rl.SHORT_RULES, "allowed"), "custom: supplied in this request")
        else:
            rules = rl.TEMPLATES[_choice(body, "template", tuple(rl.TEMPLATES), "us_equity_base")]
        out: dict = {"rules": rl.describe(rules)}
        if body.get("round") is not None:
            rb = body["round"]
            _only(rb, {"price", "direction"}, "round")
            px = _num(rb, "price", 10.0, 1e-9, 1e9)
            direction = _choice(rb, "direction", ("down", "up", "nearest"), "nearest")
            out["round"] = {"price": px, "direction": direction, "rounded": rl.round_to_tick(px, rules, direction), "on_tick": rl.on_tick(px, rules), "tick": float(rules.tick.tick(px))}
        if body.get("order") is not None:
            o = body["order"]
            _only(o, {"side", "quantity", "price", "order_type", "ts", "ref_price", "position", "short_restricted", "best_bid"}, "order")
            c = rl.check_order(rules, _choice(o, "side", (1, -1), 1), _num(o, "quantity", 100.0, 1e-9, 1e12), _num(o, "price", None, 1e-9, 1e9, nullable=True), _choice(o, "order_type", ("limit", "market"), "limit"),
                               _ts(o["ts"], "ts") if o.get("ts") is not None else None, _num(o, "ref_price", None, 1e-9, 1e9, nullable=True), _num(o, "position", 0.0, -1e12, 1e12), _bool(o, "short_restricted", False),
                               _num(o, "best_bid", None, 1e-9, 1e9, nullable=True))
            out["order"] = {"ok": c.ok, "rejections": c.rejections, "adjusted": c.adjusted}
        if body.get("fills") is not None:
            items = _list(body, "fills", CAPS["fills"], 0)
            rows = []
            for f in items:
                if not isinstance(f, dict) or set(f) - {"ts", "quantity", "price", "ref_price"}:
                    raise ApiError("each fill is an object with ts, quantity, price, ref_price")
                q, px = _numbers([f.get("quantity")], "quantity")[0], _numbers([f.get("price")], "price", True)[0]
                rp = _numbers([f["ref_price"]], "ref_price", True)[0] if f.get("ref_price") is not None else float("nan")
                if abs(q) > 1e12 or px > 1e9 or (rp == rp and rp > 1e9):
                    raise ApiError("a fill's quantity is at most 1e12 in size and its prices at most 1e9")
                rows.append({"ts": _ts(f.get("ts"), "ts"), "quantity": q, "price": px, "ref_price": rp})
            v = rl.check_fills(rules, pd.DataFrame(rows, columns=["ts", "quantity", "price", "ref_price"])) if rows else pd.DataFrame(columns=["index", "code", "text"])
            out["fills"] = {"checked": len(rows), "violations": v.to_dict("records")}
        return self._env("execsim_rules", out, "user_file", ["templates are illustrative except the base US tick increments"], ["a price is on the grid when it is a whole number of ticks in exact decimal arithmetic"])

    # ------------------------------------------------------------------------------------------------------------------------------ settlement
    def _run_settlement(self, body: dict) -> dict:
        _only(body, {"asset_class", "trade_date", "calendar", "lag", "trades", "on"}, "/api/execsim/settlement")
        ac = _choice(body, "asset_class", tuple(stl.CYCLES), "us_equity")
        cal = _choice(body, "calendar", ("US", "US_TRADING", "TARGET", "GBLO", "WEEKDAY", "24x7", "US+TARGET"), "US")
        td = _ts(body.get("trade_date", "2024-07-03"), "trade_date")
        lag = _num(body, "lag", None, 0, 10, integer=True, nullable=True)
        lag_used = stl.settlement_lag(ac, td) if lag is None else lag
        out = {"asset_class": ac, "trade_date": str(td.date()), "lag_business_days": lag_used, "cycle_in_force": stl.settlement_lag(ac, td), "cycle_source": stl.SOURCES[ac], "settlement_date": str(stl.settlement_date(td, lag_used, cal).date())}
        if body.get("trades") is not None:
            book = stl.SettlementBook(cal)
            for t in _list(body, "trades", CAPS["trades"], 0):
                if not isinstance(t, dict) or set(t) - {"date", "amount", "currency", "lag"}:
                    raise ApiError("each trade is an object with date, amount, currency, lag")
                d = _ts(t.get("date"), "date")
                book.add(d, _str(t, "currency", "USD", 8), _numbers([t.get("amount")], "amount")[0], _num(t, "lag", stl.settlement_lag(ac, d), 0, 10, integer=True))
            on = _ts(body.get("on", str(td.date())), "on")
            out["report"] = book.report(on)
            out["cash_account"] = stl.cash_account_buying_power(book, on)
        return self._env("execsim_settlement", out, "user_file", ["holidays are the rule-based ones of the calendar module: one-off closures are not in them"], ["identity: settled + unsettled = trade-date cash"])

    # ------------------------------------------------------------------------------------------------------------------------------ participation
    def _run_participation(self, body: dict) -> dict:
        _only(body, {"quantity", "volumes", "rate", "lot", "share", "max_adv_share", "adv", "basis"}, "/api/execsim/participation")
        vols = _numbers(_list(body, "volumes", CAPS["values"]), "volumes")
        if any(v < 0 for v in vols):
            raise ApiError("volumes must not be negative")
        mas = _num(body, "max_adv_share", None, 1e-6, 1.0, nullable=True)
        adv = _num(body, "adv", None, 1e-9, 1e15, nullable=True)
        if (mas is None) != (adv is None):
            raise ApiError("max_adv_share and adv go together")
        q = _num(body, "quantity", 1000.0, 1e-9, 1e12)
        r = part.pov_schedule(q, vols, _num(body, "rate", 0.1, 1e-4, 0.99), _num(body, "lot", 1.0, 1e-9, 1e9), _choice(body, "share", ("total", "others"), "total"), mas, adv, _choice(body, "basis", ("concurrent", "prior"), "concurrent"))
        return self._env("execsim_participation", {"children": r.children, "cumulative": r.cumulative, "caps": r.caps, "unfilled": r.unfilled, "completed_at": r.completed_at, "binding": r.binding, "fill_rate": 1.0 - r.unfilled / q},
                         "user_file", ["the unfilled remainder is reported, never assumed done"], ["'concurrent' follows the volume as it prints and never uses the next interval; 'prior' uses the previous interval only"])
