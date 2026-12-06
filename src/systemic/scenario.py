"""The integration layer (MASTER_SPEC S12.0.21): one scenario that wires the platform's margin, liquidation, cash-flow, stress and execution components and says, for EVERY parameter, whether it is
CALIBRATED or HYPOTHETICAL.

    "Integrate existing margin, liquidation, cash-flow, stress and execution components; distinguish calibrated empirical models from hypothetical scenarios."

Parameter status (the registry pattern of ``src.execution_sim.assumptions``):

* ``calibrated``   estimated from data, with EVIDENCE recorded: ``source``, ``data_window``, ``method`` and ``error`` (a standard error, interval or fit error), all non-empty. A parameter submitted as
  calibrated without that evidence is DOWNGRADED to hypothetical and the report says so.
* ``hypothetical`` a value somebody chose (an illustrative default, a regulatory convention, a stress assumption). This is the default for every parameter.

The platform can calibrate a few quantities from its bundled daily prices (volatility, correlation, with standard errors: ``calibrate_returns``); it holds NO volume-in-dollars, depth, funding, margin schedule,
haircut or balance-sheet data, so those are hypothetical here unless you supply evidence. The SHOCK of a systemic scenario is hypothetical by construction (a scenario is a "what if", not a forecast), whatever
the status of the other parameters.

Presentation rule (``presentation``): the report's ``claim_level`` is ``hypothetical`` (some parameter that drives the outcome is hypothetical: refused as a forecast by ``require_calibrated``),
``calibrated_inputs`` (every non-shock parameter is calibrated: the result is a CONDITIONAL simulation, "if this shock occurred, with these estimated frictions") and never a prediction. A simulated systemic
cascade is an illustration of a mechanism in every case; ``is_prediction`` is always false.

Components wired (each is a reuse or a call of the modules in this package, itself reusing the platform's code):
``fire_sale`` (``firesale.equilibrium_fire_sale`` + the linear theory), ``agents`` (``agents.simulate``, with the conservation identities), ``collateral`` (``funding.forced_liquidation``,
and the cross-check of ``funding.margin_call_price`` against the event engine through ``src.execution_sim.scenarios.margin_liquidation``), ``liquidity`` (``liquidity.lvar_endogenous``, which prices
the liquidation with ``src.algo.liquidation``) and ``cashflow`` (``funding.cashflow_waterfall``, the cost model of ``src.cashflow``).
"""

from __future__ import annotations

import math

import numpy as np

from . import agents as ag
from . import firesale as fs
from . import funding as fd
from . import liquidity as lq
from .measures import SystemicError

EVIDENCE_KEYS = ("source", "data_window", "method", "error")
STATUSES = ("calibrated", "hypothetical")

# name: (default, low, high, integer, unit, component, label)
PARAMS: dict[str, tuple] = {
    "n_agents": (40, 2, 400, True, "count", "structure", "Number of leveraged institutions"),
    "n_assets": (4, 1, 12, True, "count", "structure", "Number of assets"),
    "seed": (0, 0, 10 ** 6, True, "seed", "structure", "Random seed of the population"),
    "position": (100.0, 1.0, 1e6, False, "dollars", "balance sheet", "Typical position per institution (reference price 1)"),
    "size_sigma": (0.5, 0.0, 2.0, False, "log-sd", "balance sheet", "Dispersion of institution sizes"),
    "margin_low": (0.15, 0.02, 0.9, False, "fraction", "funding", "Lowest initial margin (equity / assets)"),
    "margin_high": (0.30, 0.02, 0.9, False, "fraction", "funding", "Highest initial margin"),
    "concentration": (2.0, 0.1, 100.0, False, "dirichlet", "balance sheet", "Portfolio concentration (large = diversified, overlapping)"),
    "dollar_scale": (1e5, 1.0, 1e9, False, "dollars/unit", "scale", "Dollars per unit of balance-sheet value (turns the model's units into a book for the liquidity and cash-flow components)"),
    "depth_total": (40000.0, 1.0, 1e12, False, "dollars", "market", "Total market depth: dollars of net selling that move the price by 100%"),
    "shock": (-0.05, -0.9, -0.001, False, "return", "scenario", "Exogenous return of the first asset"),
    "haircut": (0.25, 0.0, 0.95, False, "fraction", "collateral", "Collateral haircut"),
    "penalty": (0.05, 0.0, 0.5, False, "fraction", "collateral", "Forced-sale price concession"),
    "vol_daily": (0.015, 0.001, 0.2, False, "per day", "liquidity", "Daily volatility of each asset (also the impact scale)"),
    "correlation": (0.4, -0.05, 0.99, False, "correlation", "liquidity", "Constant correlation of the assets"),
    "adv_dollars": (5e6, 1e3, 1e13, False, "dollars/day", "liquidity", "Average daily dollar volume of each asset"),
    "participation": (0.10, 0.005, 1.0, False, "fraction", "liquidity", "Share of the day's volume the liquidation may take"),
    "adv_haircut": (0.5, 0.0, 0.95, False, "fraction", "liquidity", "Fall of the traded volume under stress"),
    "redemption_share": (0.10, 0.0, 0.9, False, "fraction", "cash flow", "Daily redemption demand as a share of the fund (first day)"),
    "cash_buffer": (0.05, 0.0, 1.0, False, "fraction", "cash flow", "Cash held as a share of the fund"),
    "engine_leverage": (1.9, 1.2, 1.99, False, "x equity", "execution check", "Leverage of the event-engine margin check"),
    "engine_maintenance": (0.25, 0.05, 0.6, False, "fraction", "execution check", "Maintenance margin of the event-engine margin check"),
}


class HypotheticalScenarioError(ValueError):
    """A hypothetical-parameter outcome was asked to be presented as a forecast or as calibrated."""


def evidence_ok(ev) -> bool:
    """A structured evidence record: ``source``, ``data_window`` and ``method`` are non-empty descriptive STRINGS and ``error`` a non-empty string or a finite non-negative number (a standard error, an
    interval width or a fit error). Booleans, numbers in place of descriptions and empty values are not evidence. The record is self-reported: the status is never checked against the data it cites."""
    if not isinstance(ev, dict):
        return False
    for k in ("source", "data_window", "method"):
        v = ev.get(k)
        if not isinstance(v, str) or not v.strip():
            return False
    err = ev.get("error")
    if isinstance(err, bool):
        return False
    if isinstance(err, str):
        return bool(err.strip())
    return isinstance(err, (int, float)) and math.isfinite(err) and err >= 0


def calibrate_returns(returns, names=None, window_label: str = "") -> dict:
    """The calibration the platform CAN do from daily returns: per-asset daily volatility with its standard error (``sd/sqrt(2(n-1))`` under normality: approximate) and the average pairwise
    correlation with a Fisher-z standard error. Returns parameter values and ready-made evidence records (source: the series you supplied; method; error). Historical data: an estimate of the PAST
    sample, not a forecast."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 60 or x.shape[1] < 2 or not np.all(np.isfinite(x)):
        raise SystemicError("returns must be a finite matrix with at least 60 rows and 2 columns")
    n, k = x.shape
    sd = x.std(axis=0, ddof=1)
    if np.any(sd <= 0):
        raise SystemicError("a constant return series cannot be calibrated")
    c = np.corrcoef(x, rowvar=False)
    avg = float((c.sum() - k) / (k * (k - 1)))
    se_vol = float(np.mean(sd) / math.sqrt(2.0 * (n - 1)))
    se_corr = float(1.0 / math.sqrt(max(n - 3, 1)))
    win = window_label or f"{n} daily observations"
    ev = lambda m, e: {"source": "the return series supplied (platform bundled prices or user file)", "data_window": win, "method": m, "error": e}
    return {"vol_daily": float(sd.mean()), "correlation": avg, "volatilities": sd.tolist(), "evidence": {"vol_daily": ev("sample standard deviation of daily returns, averaged over assets", f"standard error about {se_vol:.5f} per asset (normal approximation)"),
                                                                                                       "correlation": ev("average pairwise sample correlation", f"Fisher-z standard error about {se_corr:.4f} per pair (independent observations assumed)")}}


def build(values: dict | None = None, evidence: dict | None = None) -> dict:
    """Validate the parameter values (strict numbers within their ranges) and attach each parameter's status. ``evidence`` maps parameter name -> evidence record; a parameter with complete evidence is
    ``calibrated``, any other is ``hypothetical`` (a record that is incomplete is reported as downgraded)."""
    values = values or {}
    evidence = evidence or {}
    extra = set(values) - set(PARAMS)
    if extra:
        raise SystemicError(f"unknown parameter {sorted(extra)[0]!r}; the scenario takes {sorted(PARAMS)}")
    bad = set(evidence) - set(PARAMS)
    if bad:
        raise SystemicError(f"evidence given for an unknown parameter {sorted(bad)[0]!r}")
    rows, val = [], {}
    for name, (default, lo, hi, integer, unit, comp, label) in PARAMS.items():
        raw = values.get(name, default)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or not lo <= raw <= hi:
            raise SystemicError(f"{name} must be a number between {lo:g} and {hi:g}")
        if integer and raw != int(raw):
            raise SystemicError(f"{name} must be a whole number")
        v = int(raw) if integer else float(raw)
        val[name] = v
        ev = evidence.get(name)
        status, note = "hypothetical", ("illustrative default" if name not in values else "value chosen by the user")
        if name == "shock":
            note = "a scenario shock is a what-if, hypothetical by construction"
            if ev is not None:
                note += " (evidence ignored)"
        elif name in ("n_agents", "n_assets", "seed"):
            status, note, ev = "structure", "a structural setting of the simulation, not an estimated quantity", None
        elif ev is not None:
            if evidence_ok(ev):
                status, note = "calibrated", "evidence recorded"
            else:
                note = f"DOWNGRADED: calibration evidence needs non-empty {list(EVIDENCE_KEYS)}"
        rows.append({"name": name, "label": label, "value": v, "unit": unit, "component": comp, "status": status, "evidence": ev if status == "calibrated" else None, "note": note})
    if val["margin_low"] > val["margin_high"]:
        raise SystemicError("margin_low must not exceed margin_high")
    return {"values": val, "table": rows}


def claim_level(table) -> dict:
    """``hypothetical`` when any outcome-driving parameter (every one except the structural settings and the shock) is hypothetical; ``calibrated_inputs`` when all of them are calibrated."""
    drivers = [r for r in table if r["status"] in ("calibrated", "hypothetical") and r["name"] != "shock"]
    hyp = [r["name"] for r in drivers if r["status"] == "hypothetical"]
    cal = [r["name"] for r in drivers if r["status"] == "calibrated"]
    level = "calibrated_inputs" if not hyp else "hypothetical"
    return {"claim_level": level, "hypothetical_parameters": hyp, "calibrated_parameters": cal, "is_prediction": False, "may_be_presented_as_forecast": False,
            "statement": ("HYPOTHETICAL SCENARIO: " + f"{len(hyp)} of {len(drivers)} outcome-driving parameters are hypothetical. This is an illustration of a mechanism, not a forecast." if hyp else
                          "Every outcome-driving parameter carries calibration evidence, but the shock is a what-if and a simulated cascade is an illustration: a conditional simulation, not a forecast.")}


def require_calibrated(report: dict, purpose: str = "this claim") -> None:
    """Refuses (raises ``HypotheticalScenarioError``) to use a scenario with hypothetical parameters for ``purpose`` such as 'a forecast' or 'a calibrated estimate'."""
    cl = report["presentation"]
    if cl["claim_level"] != "calibrated_inputs":
        raise HypotheticalScenarioError(f"refused: {purpose} needs calibrated parameters, but these are hypothetical: {', '.join(cl['hypothetical_parameters'])}")


def engine_crosscheck(leverage: float, maintenance: float, drift: float = -0.02, days: int = 30, capital: float = 1_000_000.0) -> dict:
    """Run the event engine through ``src.execution_sim.scenarios.margin_liquidation`` and compare ITS margin-call price with ``funding.margin_call_price`` computed from the balance sheet the engine
    opened (bought at the next close ``100 exp(drift)`` with ``leverage x capital / 100`` units, so debt = units x fill price - capital)."""
    import warnings

    from ..execution_sim import scenarios as sc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eng = sc.margin_liquidation(leverage=leverage, drift=drift, days=days, maintenance=maintenance, capital=capital)
    units = leverage * capital / 100.0
    fill = 100.0 * math.exp(drift)
    mine = fd.margin_call_price(units, units * fill - capital, maintenance)
    return {"engine_p_star": float(eng["p_star"]), "closed_form_p_star": mine, "abs_difference": abs(mine - float(eng["p_star"])), "engine_checks_ok": bool(eng["ok"]), "engine_margin_calls": eng["margin_calls"],
            "engine_first_call": eng["first_call"], "reuses": eng["reuses"]}


def run(values: dict | None = None, evidence: dict | None = None, include_engine: bool = True) -> dict:
    """Build the scenario and run every component. Returns the parameter table, the claim level and the components' results."""
    sc = build(values, evidence)
    v = sc["values"]
    n, m = v["n_agents"], v["n_assets"]
    pop = ag.draw_population(n, m, v["seed"], v["position"], v["size_sigma"], v["margin_low"], v["margin_high"], 0.0, v["concentration"])
    D = np.full(m, v["depth_total"] / m)
    r0 = np.zeros(m)
    r0[0] = v["shock"]
    debt = pop["holdings"].sum(axis=1) * (1.0 - pop["margin0"])
    lin = fs.fire_sale_linear(pop["holdings"], debt, D, r0)
    eq = fs.equilibrium_fire_sale(pop["holdings"], debt, D, r0)
    sim = ag.simulate(pop["holdings"], pop["margin0"], D, r0, pop["maintenance"], pop["target"], "clearing", 60)
    seq = ag.simulate(pop["holdings"], pop["margin0"], D, r0, pop["maintenance"], pop["target"], "sequential", 200)
    out = {"parameters": sc["table"], "presentation": claim_level(sc["table"]), "values": v}
    out["fire_sale"] = {"regime": lin["regime"], "spectral_radius": lin["spectral_radius"], "linear_first_round": lin["first_round"], "linear_total": lin["total"], "nonlinear_returns": eq["returns"], "status": eq["status"],
                        "n_defaulted": eq["n_defaulted"], "equity_loss_share": eq["equity_loss_share"], "overlap_mean": float(np.mean(fs.overlap_matrices(pop["holdings"])["min_overlap"]))}
    out["agents"] = {"clearing_returns": sim["returns"], "sequential_returns": seq["returns"], "sequential_rounds": seq["rounds"], "n_insolvent": sim["n_insolvent"], "lender_loss": sim["lender_loss"],
                     "conservation": sim["conservation"], "market_maker_pnl": sim["market_maker"]["mark_to_market_pnl"], "agrees_with_aggregate_solver": float(np.max(np.abs(sim["prices"] - eq["prices"])))}
    typical_value = float(pop["holdings"].sum(axis=1).mean())
    typical_debt = typical_value * (1.0 - float(pop["margin0"].mean()))
    pe = 1.0 + v["shock"] * 2.0                                                  # a typical borrower's collateral falls by twice the shock (an ASSUMED stress multiple for the demonstration)
    out["collateral"] = {"typical_value": typical_value, "typical_debt": typical_debt, "value_after_stress": typical_value * pe,
                         "forced_liquidation": fd.forced_liquidation(typical_value * pe, typical_debt, v["haircut"], v["penalty"]), "stress_multiple_assumed": 2.0,
                         "state": fd.collateral_state([typical_value * pe], [v["haircut"]], typical_debt)}
    cov = v["vol_daily"] ** 2 * (v["correlation"] * np.ones((m, m)) + (1 - v["correlation"]) * np.eye(m))
    pos = np.full(m, typical_value / m * v["dollar_scale"])                        # a typical institution's book in dollars (the balance sheet is in reference-price units)
    try:
        out["liquidity"] = {k: x for k, x in lq.lvar_endogenous(pos, cov, np.full(m, v["adv_dollars"]), None, 0.99, v["participation"], 0.0004, adv_haircut=v["adv_haircut"]).items() if k != "by_asset"}
        out["liquidity"]["book_dollars"] = float(pos.sum())
        out["liquidity"]["unstressed"] = {k: x for k, x in lq.lvar_endogenous(pos, cov, np.full(m, v["adv_dollars"]), None, 0.99, v["participation"], 0.0004).items() if k in ("days", "cost", "lvar_endogenous")}
    except SystemicError as e:
        out["liquidity"] = {"error": str(e)}
    fund = float(pos.sum())
    demands = [fund * v["redemption_share"], fund * v["redemption_share"] * 0.5, fund * v["redemption_share"] * 0.25]
    try:
        cf = fd.cashflow_waterfall(pos, np.full(m, v["adv_dollars"]), np.full(m, v["vol_daily"]), demands, cash=fund * v["cash_buffer"], participation=v["participation"], adv_haircut=v["adv_haircut"])
        out["cashflow"] = {"survived": cf["survived"], "first_shortfall_day": cf["first_shortfall_day"], "total_shortfall": cf["total_shortfall"], "total_cost": cf["total_cost"], "identities": cf["identities"], "days": cf["days"]}
    except SystemicError as e:
        out["cashflow"] = {"error": str(e)}
    if include_engine:
        out["engine_crosscheck"] = engine_crosscheck(v["engine_leverage"], v["engine_maintenance"])
    out["caveats"] = ["A simulated systemic cascade illustrates a mechanism; it is not a prediction.",
                    "Parameters marked hypothetical are values somebody chose; the platform holds no depth, haircut, funding or balance-sheet data.",
                    "The fire-sale, agent, collateral, liquidity and cash-flow components share the scenario's parameters but are separate models: their results are not additive."]
    return out
