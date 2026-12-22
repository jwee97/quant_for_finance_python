"""Cross-workspace inputs of the portfolio engine (MASTER_SPEC S10.0.18, S12, S18.0.12/13/28): everything another lab hands to the allocation and the contract-shaped record the allocation hands back.

* :func:`apply_asof` makes the decision date explicit and point in time: the window of a dated source is cut at ``asof`` (a date after the last day is refused; a table without dates is refused).
* :func:`distribution_contracts` returns the predictive distributions the allocation consumed as :class:`src.research.contracts.DistributionForecast` (one per asset, in the book's asset order, with the horizon in
  days, the model version and the provenance of the window) and the decision as a :class:`PortfolioDecision`: what a downstream consumer needs to audit that the book was driven by a distribution, not a point estimate.
* :func:`apply_systemic_caps` turns per-asset exposure caps derived from a systemic-risk study into HARD per-asset bounds of the constraint set, so the solver cannot exceed them; the cap table and which caps bind are
  reported.
* :func:`run_rates` is the rates and swaps book (S18.0.28): par swaps priced by :mod:`src.swaps`, PV01 by full repricing, a DV01 budget and a net-DV01 band as constraints, expected return from carry and roll-down.
"""

from __future__ import annotations

import datetime
import hashlib

import numpy as np
import pandas as pd

from ..portfolio.engine import core
from ..research import contracts as C
from .alpha_ml_common import Fld, Result, df_table, kv, table, text
from .api import ApiError
from .integration_inputs import PATH_KINDS, align_regime_path, parse_asset_caps, parse_regime_path
from src.utils.timeparse import as_timestamp

SYSTEMIC_ORIGINS = ["mes", "covar", "srisk", "scenario", "typed"]
QUANTILE_LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)

ASOF_FIELD = Fld("asof", "Decision date (YYYY-MM-DD; blank = the last day of the window)", "text", "", hi=10,
                 help="point in time: the window is cut at this date and nothing after it is read; a date after the last day is refused; needs dated data (not your own typed table)")
REGIME_PATH_FIELDS = [
    Fld("regime_path_text", "External regime path: 'YYYY-MM-DD:p1|p2;...' filtered probabilities (blank = fit the engine's own hidden-Markov model)", "text", "", hi=40000,
        help="handed over from the Regime Research Lab: one row per date, the probabilities of each state FILTERED at that date. Refused when smoothed, when dated after the window, off the window's calendar or stale."),
    Fld("regime_path_kind", "What the path is", "select", "filtered_realtime", options=list(PATH_KINDS), help="only filtered_realtime is accepted; filtered_insample (parameters fitted on the whole series) and smoothed are refused with the reason"),
    Fld("regime_path_ref", "Reference of the study that produced the path (optional label)", "text", "", hi=60),
]
SYSTEMIC_FIELDS = [
    Fld("use_systemic", "Systemic-risk exposure caps (from the Systemic Risk Lab)", "check", False),
    Fld("systemic_caps_text", "Caps 'SPY:0.10, TLT:0.25' (maximum weight per asset; assets not named keep the general maximum)", "text", "", hi=900, show=("use_systemic", [True]),
        help="derived from an MES, CoVaR, SRISK or scenario output by a stated rule; enforced as hard bounds on |weight| (a short is limited by the same cap)"),
    Fld("systemic_origin", "What the caps are derived from", "select", "mes", options=list(SYSTEMIC_ORIGINS), show=("use_systemic", [True]), help="labelled in the result; typed caps are your own assumption"),
    Fld("systemic_ref", "Reference of the study (optional label)", "text", "", hi=60, show=("use_systemic", [True])),
]


# ------------------------------------------------------------------------------------------------------------------------------------------ decision date
def apply_asof(ctx, p: dict):
    """Cut ``ctx.returns`` at the decision date ``p['asof']`` (blank: unchanged). Refuses a date after the last day of the window, an undated table and fewer than 120 remaining rows."""
    raw = str(p.get("asof", "")).strip()
    if not raw:
        return ctx
    try:
        d = as_timestamp(datetime.date.fromisoformat(raw))
    except ValueError:
        raise ApiError("asof must be a date written YYYY-MM-DD") from None
    R = ctx.returns
    if not isinstance(R.index, pd.DatetimeIndex):
        raise ApiError("a decision date needs dated returns; your own table (user_file) has no dates")
    if d > R.index[-1]:
        raise ApiError(f"the decision date {d.date()} is after the last day of the data window ({R.index[-1].date()}): that would be information from the future")
    cut = R.loc[:d]
    if len(cut) < 120:
        raise ApiError(f"only {len(cut)} days of the window end on or before {d.date()}; at least 120 are needed")
    ctx.returns = cut
    ctx.description += f" Decision date {cut.index[-1].date()}: nothing after it is used."
    return ctx


# ------------------------------------------------------------------------------------------------------------------------------------------ regime path
def external_regime_path(ctx, p: dict, n_states: int | None):
    """``(path or None, notes)``: the parsed, point-in-time-checked external regime path of a request (``None`` when the request has none)."""
    txt = str(p.get("regime_path_text", ""))
    if not txt.strip():
        return None, []
    path = parse_regime_path(txt, str(p.get("regime_path_kind", "filtered_realtime")), n_states)
    path, notes = align_regime_path(path, ctx.returns.index)
    ref = str(p.get("regime_path_ref", "")).strip()
    notes.insert(0, f"EXTERNAL REGIME PATH ({len(path)} filtered rows {path.index[0].date()} to {path.index[-1].date()}{', ' + ref if ref else ''}): the regime moments weight the window's days by the handed-over filtered probabilities; "
                    "the transition matrix is estimated from the path; the engine fitted no regime model of its own. The regime-return link is an association learned from the past.")
    return path, notes


# ------------------------------------------------------------------------------------------------------------------------------------------ systemic caps
def apply_systemic_caps(cons: core.EngineConstraints, p: dict, assets: list) -> tuple[list, list]:
    """Hard per-asset bounds from the systemic caps: ``upper_i = min(max_weight, cap_i)``, and where shorts are allowed ``lower_i = max(min_weight, -cap_i)`` (an exposure cap limits |w|). Returns ``(notes, rows)``."""
    caps = parse_asset_caps(p["systemic_caps_text"], assets)
    up, lo = dict(cons.upper or {}), dict(cons.lower or {})
    rows = []
    for a, cap in caps.items():
        new_up = min(float(up.get(a, cons.max_weight)), cap)
        up[a] = new_up
        if cons.min_weight < 0:
            lo[a] = max(float(lo.get(a, cons.min_weight)), -cap)
        rows.append([a, cap, float(cons.max_weight), new_up])
    cons.upper, cons.lower = up, lo
    notes = [f"SYSTEMIC CAPS ({p.get('systemic_origin', 'typed')}{', ' + str(p['systemic_ref']) if p.get('systemic_ref') else ''}): {len(caps)} asset(s) capped as hard bounds on the weight (and, if shorts are allowed, on the short). "
             "A cap is a risk policy derived from an association-based measure (MES, CoVaR, SRISK) or a scenario: it is not a forecast and not evidence that the capped assets cause systemic losses."]
    return notes, rows


def systemic_cap_block(rows: list, weights: pd.Series | None) -> dict:
    out = []
    for a, cap, general, applied in rows:
        w = float(weights[a]) if weights is not None and a in weights.index else None
        out.append([a, cap, general, applied, w, "binding" if w is not None and abs(abs(w) - applied) < 1e-6 else ("ok" if w is not None else "n/a")])
    return table("Systemic exposure caps and the book that respects them", ["asset", "systemic cap", "general maximum", "bound applied", "weight", "status"], out,
                 "the cap is a hard bound of the optimisation: a binding cap costs utility (its shadow price is in the table of binding constraints)")


def systemic_caps_from_measure(names: list, values: list, base_cap: float, strength: float, floor_cap: float = 0.0) -> dict:
    """The stated rule that turns a non-negative systemic measure per asset into caps: ``s_i = x_i / max_j x_j`` in [0, 1] and ``cap_i = base_cap (1 - strength s_i)``, never below ``floor_cap``. ``x`` is an MES, an SRISK
    shortfall, a |Delta CoVaR| or a scenario loss: a larger measure gives a smaller cap. The rule is a risk-policy choice (the strength is yours), not an estimate."""
    if len(names) != len(values) or not names:
        raise ApiError("one value per asset is needed")
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ApiError("the systemic measure must be finite and non-negative per asset (a loss or a shortfall: larger = more systemic)")
    if not (0.0 < base_cap <= 1.0 and 0.0 <= strength <= 1.0 and 0.0 <= floor_cap <= base_cap):
        raise ApiError("need 0 < base_cap <= 1, 0 <= strength <= 1 and 0 <= floor_cap <= base_cap")
    top = float(x.max())
    s = x / top if top > 0 else np.zeros_like(x)
    return {n: float(max(floor_cap, base_cap * (1.0 - strength * si))) for n, si in zip(names, s)}


# ------------------------------------------------------------------------------------------------------------------------------------------ distribution contracts
def window_hash(returns: pd.DataFrame) -> str:
    return hashlib.sha256(np.ascontiguousarray(returns.to_numpy(dtype=float)).tobytes()).hexdigest()[:16]


def distribution_contracts(res: dict, inp, ctx, p: dict) -> dict | None:
    """The predictive distributions a ``distributional`` allocation consumed and the decision it produced, as research contracts (``None`` when the window is undated or no book was returned)."""
    ss = res.get("scenario_summary")
    R = inp.returns
    if not ss or res.get("weights") is None or not isinstance(R.index, pd.DatetimeIndex):
        return None
    as_of = R.index[-1]
    assets = list(inp.assets)
    scen = str(p.get("scenarios", "student_t_copula"))
    generator = str(p.get("density_model")) if scen == "density_forecast" else scen
    mv = f"{generator}-{window_hash(R)[:8]}"
    prov = C.Provenance(source=ctx.source, dataset_key=f"{ctx.source}:{','.join(assets)}:{len(R)}", content_hash=window_hash(R), observed_through=as_of, available_through=as_of,
                        lineage=(f"returns window {R.index[0].date()} to {as_of.date()}", f"scenario generator {scen}"), label=ctx.description[:120])
    has_density = scen == "density_forecast"
    if ss["mean_retained"]:
        mean_note = ("the predictive means of the density were kept (center = sample)" if has_density else
                     "the scenario means are the window's own sample means (center = sample); this generator has no predictive density, so they are not forecasts")
    else:
        mean_note = "the scenario means were set to the expected-return inputs (center = inputs); the shape and spread of the scenarios were kept"
    dependence_note = {"historical": "no distribution is assumed: the scenarios are overlapping historical horizon-period sums of the window (they overlap, so they are not independent), and the dependence between assets is the empirical one, with no copula",
                       "student_t_copula": "the margins are Student-t with the window's sample mean and sample standard deviation as location and scale and the degrees of freedom fitted by maximum likelihood on the standardised values (per asset) as a t with unit variance (scale = sqrt((nu - 2) / nu)), bounded to [2.1, 200] (a value at a bound means the data did not pin it down), and the dependence between assets is a Gaussian copula with the sample correlation, which is first repaired to the nearest positive-definite correlation matrix if the sample one is singular (eigenvalues raised to 1e-8) and the uniform draws are clipped to [1e-6, 1 - 1e-6] before the quantile transform",
                       "density_forecast": f"the margins are the predictive densities of the {p.get('density_model')} model fitted to each asset on the window only, and the dependence between assets is a Gaussian copula fitted on the window"}.get(
        scen, f"scenario generator {scen}: its dependence structure is not described here")
    value_note = {"historical": "values are overlapping horizon-day sums of the daily simple returns (not compounded), decimal",
                  "student_t_copula": "values are Student-t draws for the horizon: location = horizon x the daily sample mean, scale = sqrt(horizon) x the daily t scale (a stated approximation: a sum of t variables is not t, and the draws are not compounded), decimal"}.get(
        scen, "values are simple returns over the horizon (the exponential of a log-return sum minus one), decimal")
    assumptions = (f"horizon {inp.horizon} trading days", value_note, mean_note, dependence_note)
    forecasts = []
    for a, q in zip(ss["assets"], ss["asset_quantiles"]):
        forecasts.append(C.DistributionForecast(asset=a, as_of=as_of, horizon_days=float(inp.horizon), model_version=mv, provenance=prov, levels=tuple(ss["levels"]), values=tuple(float(v) for v in q),
                                                calibration={}, assumptions=assumptions, scale="decimal"))
    w = {a: float(v) for a, v in res["weights"].items()}
    status = res["status"] if res["status"] in ("optimal", "feasible", "infeasible") else "fallback"
    cons = {"max_weight": float(p["max_weight"]), "max_gross": float(p["gross_max"]), "long_only": float(p["min_weight"]) >= 0.0}
    decision = C.PortfolioDecision(decision_id="dec-" + hashlib.sha256((repr(sorted(w.items())) + str(as_of) + mv).encode()).hexdigest()[:16], as_of=as_of, weights=w,
                                   objective=f"expected utility ({p.get('utility', 'crra')}, parameter {p.get('param')}) of the scenarios of {generator}", solver_status=status, constraints=cons,
                                   forecast_ids=tuple(f"{a}@{mv}" for a in assets), assumed_cost_bps=float(p["cost_bps"]), assumptions=assumptions)
    margins = ((res.get("details") or {}).get("scenarios") or {}).get("margins") or {}
    unc = {a: {"predictive_sd": m.get("predictive_sd"), "predictive_mean": m.get("predictive_mean"), "training_rows": m.get("training_rows")} for a, m in margins.items()} if margins else {}
    return {"asset_order": assets, "horizon_days": float(inp.horizon), "currency": "USD" if ctx.source == "platform" else "", "units": {"returns": "simple return over the horizon, decimal", "weights": "fraction of capital"},
            "as_of": str(as_of.date()), "model_version": mv, "dataset": {"source": ctx.source, "key": prov.dataset_key, "content_hash": prov.content_hash, "observed_through": str(as_of.date())},
            "uncertainty": {"per_asset": unc, "portfolio_return_quantiles": dict(zip((str(x) for x in ss["levels"]), ss["portfolio_quantiles"])), "n_scenarios": ss["n"]},
            "distribution_forecasts": [C.to_dict(f) for f in forecasts], "decision": C.to_dict(decision)}


# ------------------------------------------------------------------------------------------------------------------------------------------ rates and swaps
RATES_SOURCE_TEXT = "SIMULATED (ASSUMED): a zero curve and a yield-change covariance that you set (the platform holds no yield-curve or swap history); neither market data nor a seeded world whose true parameters are known"
RATES_FIELDS = [
    Fld("tenors_text", "Swap tenors in years, pay-fixed (e.g. '2, 5, 10, 30'; a negative weight receives fixed)", "text", "2, 5, 10", hi=60),
    Fld("curve_level", "Zero-curve level (decimal, 0.045 = 4.5%): ASSUMED, the platform holds no yield curves", "number", 0.045, 0.0, 0.15),
    Fld("curve_slope", "Curve slope: zero rate rises by this much from 0 to 30 years (decimal)", "number", 0.01, -0.03, 0.05),
    Fld("rate_vol_bp", "Volatility of yield changes (bp per year): ASSUMED", "number", 100.0, 10.0, 400.0),
    Fld("corr_decay", "Correlation of yield changes decays as exp(-d |T_i - T_j|), d =", "number", 0.04, 0.0, 1.0, help="0: perfectly correlated parallel moves; larger: curve moves are less parallel"),
    Fld("horizon", "Holding horizon (days)", "int", 21, 1, 252),
    Fld("capital", "Capital of the book (currency)", "number", 1e7, 1e4, 1e12),
    Fld("max_notional", "Largest notional per swap as a multiple of capital (|weight|)", "number", 3.0, 0.1, 20.0),
    Fld("dv01_limit", "Gross DV01 limit (currency per bp: sum |position| x PV01)", "number", 15000.0, 1.0, 1e9),
    Fld("use_net_dv01", "Net DV01 band (currency per bp)", "check", True),
    Fld("net_dv01_lo", "Net DV01 lower bound", "number", -2000.0, -1e9, 1e9, show=("use_net_dv01", [True])),
    Fld("net_dv01_hi", "Net DV01 upper bound", "number", 2000.0, -1e9, 1e9, show=("use_net_dv01", [True])),
    Fld("use_carry", "Expected return from carry and roll-down (curve unchanged), else zero", "check", False),
    Fld("risk_aversion", "Risk aversion lambda", "number", 5.0, 0.01, 200.0),
    Fld("cost_bps", "Trading cost (bp of notional per unit traded)", "number", 0.5, 0.0, 50.0),
]


def _parse_tenors(text_: str) -> list[int]:
    out = []
    for part in [x for x in str(text_).replace(";", ",").split(",") if x.strip()]:
        try:
            v = float(part)
        except ValueError:
            raise ApiError(f"tenors_text: {part.strip()!r} is not a number of years") from None
        if v != int(v) or not 1 <= v <= 30:
            raise ApiError("tenors_text: whole years from 1 to 30")
        out.append(int(v))
    if not 2 <= len(out) <= 6 or len(set(out)) != len(out):
        raise ApiError("tenors_text: 2 to 6 distinct tenors")
    return sorted(out)


def rates_book(p: dict) -> dict:
    """Curves, par swaps, PV01 (full repricing of :mod:`src.swaps`), carry and the yield-change covariance of the book's swaps: a dict of the inputs of the allocation."""
    import warnings

    from ..swaps.contracts import par_swap
    from ..swaps.curves import CurveSet, DiscountCurve
    from ..swaps.risk import carry_rolldown, pv01

    val = pd.Timestamp("2024-01-02")                                                    # an illustrative valuation date: the curve is an assumption, not a market observation
    tenors_nodes = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30)
    zeros = tuple(float(p["curve_level"]) + float(p["curve_slope"]) * np.log1p(t) / np.log1p(30.0) for t in tenors_nodes)
    if min(zeros) <= 0:
        raise ApiError("the assumed zero curve must be positive at every tenor: raise the level or reduce a negative slope")
    cs = CurveSet({"USD-DISCOUNT": DiscountCurve(val, tenors_nodes, zeros, name="USD-DISCOUNT")}, {"USD-PROJ-3M": DiscountCurve(val, tenors_nodes, zeros, name="USD-PROJ-3M")})
    T = _parse_tenors(p["tenors_text"])
    names, pv, carry, par, specs = [], [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in T:
            spec = par_swap(cs, val, "2024-01-04", str((pd.Timestamp("2024-01-04") + pd.DateOffset(years=t)).date()), notional=1.0)
            names.append(f"IRS{t}Y")
            pv.append(float(pv01(spec, cs, val)))
            carry.append(float(carry_rolldown(spec, cs, val, max(int(round(int(p["horizon"]) * 365 / 252)), 1))["total"]))
            par.append(float(spec.fixed_rate))
            specs.append(spec)
    d = float(p["rate_vol_bp"]) / np.sqrt(252.0) * np.sqrt(int(p["horizon"]))          # bp over the holding period
    Tarr = np.array(T, dtype=float)
    corr = np.exp(-float(p["corr_decay"]) * np.abs(Tarr[:, None] - Tarr[None, :]))
    cov_y = (d ** 2) * corr                                                              # bp^2 over the horizon
    D = np.array(pv)                                                                     # value change per unit notional per bp: the 'return' of a unit-weight position is D x dy
    cov_r = pd.DataFrame(np.outer(D, D) * cov_y, index=names, columns=names)
    return {"names": names, "tenors": T, "pv01": pd.Series(pv, index=names), "carry": pd.Series(carry, index=names), "par_rate": pd.Series(par, index=names), "cov": cov_r, "cov_y_bp2": cov_y, "valuation": str(val.date()),
            "curve": {"tenors": tenors_nodes, "zeros": zeros}}


def run_rates(app, p) -> Result:
    if float(p["net_dv01_lo"]) > float(p["net_dv01_hi"]):
        raise ApiError("the net DV01 lower bound exceeds the upper bound")
    b = rates_book(p)
    names, capital = b["names"], float(p["capital"])
    pv = b["pv01"]
    dv01_cap = float(p["capital"]) * pv                                                  # currency per bp for weight 1: signed (pay-fixed gains when rates rise)
    mu = (b["carry"] if p["use_carry"] else pd.Series(0.0, index=names)).astype(float)
    cons = core.EngineConstraints(min_weight=-float(p["max_notional"]), max_weight=float(p["max_notional"]), gross_leverage=None, net_exposure=None, long_only=False,
                                  margin_rate={a: float(abs(pv[a])) for a in names}, margin_budget=float(p["dv01_limit"]) / capital)
    if p["use_net_dv01"]:
        cons.factor_loadings = pd.DataFrame({"net_dv01": dv01_cap})
        cons.factor_lower, cons.factor_upper = {"net_dv01": float(p["net_dv01_lo"])}, {"net_dv01": float(p["net_dv01_hi"])}
    obj = core.Objective(cov=b["cov"], mu=mu, risk_aversion=float(p["risk_aversion"]), w0=pd.Series(0.0, index=names), linear_cost=float(p["cost_bps"]) * 1e-4)
    sol = core.solve(obj, cons)
    blocks = [table("Swaps (par, priced by src.swaps on the assumed zero curve)", ["swap", "tenor (y)", "par rate", "PV01 per unit notional (currency per bp)", "PV01 of one unit of capital (currency per bp)", "carry + roll-down over the horizon (per unit)"],
                    [[a, t, b["par_rate"][a], float(pv[a]), float(dv01_cap[a]), float(b["carry"][a])] for a, t in zip(names, b["tenors"])],
                    "PV01 is the change in value for +1 bp of every zero rate by full repricing (central difference); a pay-fixed swap gains when rates rise. Expected return uses the carry and roll-down of the unchanged curve: a model figure, not a forecast.")]
    if sol.weights is None:
        blocks.append(text(f"No book: {sol.status}. {sol.reason}", "warn"))
        return Result(blocks, "simulated", "SIMULATED (assumed) zero curve and yield-change covariance: the platform holds no yield-curve or swap history, so these are numbers you set, not market data.", f"Rates book: {sol.status}.", [f"{sol.status}: {sol.reason}"])
    w = sol.weights
    empty = float(w.abs().max()) < 1e-9
    pos_dv01 = w * dv01_cap
    sigma = float(np.sqrt(w.to_numpy() @ b["cov"].to_numpy() @ w.to_numpy()))
    blocks.append(table("Book", ["swap", "weight (notional / capital)", "notional", "DV01 (currency per bp)", "share of gross DV01"],
                        [[a, float(w[a]), float(w[a]) * capital, float(pos_dv01[a]), float(abs(pos_dv01[a]) / max(float(pos_dv01.abs().sum()), 1e-300))] for a in names]))
    blocks.append(kv("Book summary (per holding horizon)", {"net DV01 (currency per bp)": float(pos_dv01.sum()), "gross DV01 (currency per bp)": float(pos_dv01.abs().sum()), "DV01 limit": float(p["dv01_limit"]),
                                                          "net DV01 band": f"{p['net_dv01_lo']:g} to {p['net_dv01_hi']:g}" if p["use_net_dv01"] else "none", "volatility (fraction of capital)": sigma, "expected return (carry)": float(mu @ w),
                                                          "yield-change volatility over the horizon (bp)": float(np.sqrt(b["cov_y_bp2"][0, 0]))},
                     "volatility is the book's P&L volatility from yield changes: sqrt(w' D C_y D w) with D the PV01 per unit notional and C_y the assumed yield-change covariance"))
    if empty:
        why = ("the expected return is zero (carry and roll-down are switched off), so the cheapest book in risk and cost is to hold nothing" if not p["use_carry"]
               else "the carry and roll-down do not pay for the risk and trading cost at this risk aversion")
        blocks.append(text(f"The optimal book is EMPTY (every weight is zero): {why}. This is the answer to the problem as posed, not a failure; switch on 'use_carry' or lower the risk aversion to see a position.", "warn"))
    if sol.binding:
        blocks.append(table("Binding constraints and shadow prices", ["family", "constraint", "side", "shadow price"], [[x["family"], x["constraint"], x["side"], x["multiplier"]] for x in sol.binding]))
    exposure = {a: float(pos_dv01[a]) for a in names}
    return Result(blocks, "simulated", "SIMULATED (assumed) zero curve and yield-change covariance: the platform holds no yield-curve or swap history, so these are numbers you set, not market data.",
                  ("EMPTY BOOK (all weights zero): " + why + ". " if empty else "") + f"Rates book: net DV01 {pos_dv01.sum():.0f}, gross DV01 {pos_dv01.abs().sum():.0f} per bp against a limit of {float(p['dv01_limit']):.0f}; volatility {sigma:.4%} of capital per horizon; certified {'optimal' if (sol.kkt or {}).get('ok') else sol.status}.",
                  [], ["Exposure is the swap's PV01 (first order): convexity, basis and collateral-discounting changes are not in the risk.",
                       "The yield-change covariance is an assumption (volatility and a decaying correlation), not an estimate from data; the optimum moves with it.",
                       "A pay-fixed weight is notional / capital; the cap on notional is a policy limit, not a market constraint."], data={"dv01": exposure, "pv01_per_unit_notional": {a: float(pv[a]) for a in names}, "empty_book": empty, "source_text": RATES_SOURCE_TEXT})
