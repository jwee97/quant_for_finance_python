"""Shared plumbing of the portfolio-engine endpoints (MASTER_SPEC section 18): the data sources, the constraint fields every allocation request takes, the strict text parsers and the result blocks.

Sources: ``simulated`` (a seeded factor-model world with a KNOWN mean and covariance: it shows whether a method recovers what was put in and how large the estimation loss is; it says nothing about a
market), ``platform`` (the bundled daily prices of the 15 ETFs, HISTORICAL, restricted to the train and validation segments of the default plan: the protected test and forward segments are never read; every
out-of-sample figure on it is a look at development data, not a holdout) and ``user_file`` (numbers typed into the request).
"""

from __future__ import annotations

import datetime
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..portfolio import cov_compare as cc
from ..portfolio import cov_registry as creg
from ..portfolio.engine import analytics as an
from ..portfolio.engine import core
from ..portfolio.engine import methods as M
from .alpha_ml_common import Fld, bars, df_table, kv, platform_prices, split_names, table, text
from .api import ApiError
from src.utils.timeparse import as_timestamp

MAX_ASSETS = 30
MAX_ROWS = 3000
COV_CHOICES = ["lw_constant_correlation", "sample", "ewma", "lw_identity", "nonlinear_shrinkage", "rmt_clipping", "factor_informed", "bayes_niw"]
SOURCE_OPTIONS = ["simulated", "platform", "user_file"]
NAME_RE = re.compile(r"[A-Za-z0-9_.\-]{1,16}\Z")


@dataclass
class Ctx:
    source: str
    returns: pd.DataFrame
    description: str
    truth: dict | None = None                        # simulated: {"mu_daily", "cov_daily"}
    adv: pd.Series | None = None                     # average daily dollar volume per asset (platform) or an assumption (simulated)
    adv_note: str = ""
    groups: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------------------------ fields
SOURCE = Fld("source", "Data", "select", "simulated", options=SOURCE_OPTIONS,
             help="simulated: a seeded world with a known mean and covariance; platform: the bundled daily ETF prices (train and validation segments only); user_file: returns you type below")
DATA = [
    SOURCE,
    Fld("n_obs", "Days (window)", "int", 750, 120, MAX_ROWS, help="simulated: days generated; platform: the most recent days of the train and validation segments"),
    Fld("n_assets", "Assets (simulated)", "int", 10, 3, MAX_ASSETS, show=("source", ["simulated"])),
    Fld("n_factors", "Factors (simulated)", "int", 3, 1, 6, show=("source", ["simulated"])),
    Fld("tails", "Tails (simulated)", "select", "gaussian", options=["gaussian", "student"], show=("source", ["simulated"])),
    Fld("mean_daily", "Mean daily return (simulated)", "number", 0.0003, -0.002, 0.005, show=("source", ["simulated"])),
    Fld("mean_dispersion", "Spread of the means across assets (simulated, daily sd)", "number", 0.0003, 0.0, 0.002, show=("source", ["simulated"])),
    Fld("seed", "Seed", "int", 0, 0, 10 ** 6),
    Fld("tickers", "Tickers (platform; blank = SPY, EFA, EEM, IEF, TLT, GLD, DBC, VNQ)", "text", "", hi=200, show=("source", ["platform"])),
    Fld("returns_text", "Returns (user_file): rows separated by ';', numbers by ','", "text", "", hi=80000, show=("source", ["user_file"]), help="simple daily returns, oldest first; at least 120 rows and 3 columns"),
    Fld("columns_text", "Column names (user_file)", "text", "", hi=200, show=("source", ["user_file"])),
]
ESTIMATION = [
    Fld("horizon", "Holding horizon (days)", "int", 21, 1, 63, help="the moments are the daily moments times this; costs are charged once per rebalance"),
    Fld("cov_method", "Covariance estimator", "select", "lw_constant_correlation", options=COV_CHOICES),
    Fld("mu_method", "Expected returns", "select", "zero", options=["zero", "sample", "bayes_stein"], help="zero: no expected-return view (the historical mean of a few years is a very noisy forecast)"),
    Fld("risk_aversion", "Risk aversion lambda", "number", 5.0, 0.01, 200.0),
]
CONSTRAINTS = [
    Fld("min_weight", "Minimum weight per asset", "number", 0.0, -1.0, 1.0),
    Fld("max_weight", "Maximum weight per asset", "number", 0.3, 0.01, 1.0),
    Fld("gross_max", "Gross leverage limit (sum |w|)", "number", 1.0, 0.1, 5.0),
    Fld("net_mode", "Net exposure", "select", "equal", options=["equal", "free"], help="equal: sum of weights = the target; free: no net constraint"),
    Fld("net_target", "Net exposure target", "number", 1.0, -1.0, 3.0, show=("net_mode", ["equal"])),
    Fld("use_turnover", "Cap the turnover (one-way sum |trade|)", "check", False),
    Fld("max_turnover", "Turnover cap", "number", 0.5, 0.0, 4.0, show=("use_turnover", [True])),
    Fld("cost_bps", "Trading cost (bp per unit traded)", "number", 5.0, 0.0, 200.0),
    Fld("start_book", "Book held now", "select", "cash", options=["cash", "equal"], help="cash: nothing held (the first build pays the whole cost); equal: 1/N held"),
]
SIM_GRID_NOTE = "SIMULATED: a seeded factor-model world with a known mean and covariance; not a market."


def parse_returns(returns_text: str, columns_text: str) -> pd.DataFrame:
    rows = [r for r in returns_text.strip().split(";") if r.strip()]
    if len(rows) < 120 or len(rows) > MAX_ROWS:
        raise ApiError(f"user_file returns need between 120 and {MAX_ROWS} rows separated by ';'")
    try:
        x = np.array([[float(v) for v in r.split(",")] for r in rows], dtype=float)
    except ValueError:
        raise ApiError("user_file returns must be numbers separated by ',' within a row") from None
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ApiError("user_file returns must be a rectangular table of finite numbers (a row with a missing or infinite value is refused: dropping it is a choice the engine cannot make for you)")
    if not 3 <= x.shape[1] <= MAX_ASSETS:
        raise ApiError(f"user_file returns need between 3 and {MAX_ASSETS} columns")
    if (np.abs(x) > 1.0).any():
        raise ApiError("user_file returns are simple returns; a value beyond +-100% is refused (are they percentages?)")
    names = split_names(columns_text, MAX_ASSETS) if columns_text.strip() else [f"X{i + 1}" for i in range(x.shape[1])]
    if len(names) != x.shape[1] or len(set(names)) != len(names) or not all(NAME_RE.match(n) for n in names):
        raise ApiError("column names must be unique, one per column, of letters, digits, '_', '.', '-'")
    return pd.DataFrame(x, columns=names, index=pd.RangeIndex(len(x)))


def load(app, p: dict, min_assets: int = 3) -> Ctx:
    """Build the data context of a request; caps are checked before anything is allocated. A request with an ``asof`` decision date has its window cut there (point in time)."""
    from .portfolio_engine_integration import apply_asof

    return apply_asof(_load(app, p, min_assets), p)


def _load(app, p: dict, min_assets: int = 3) -> Ctx:
    src = p.get("source", "simulated")
    h = int(p.get("horizon", 21))
    if src == "simulated":
        n, T, k = int(p["n_assets"]), int(p["n_obs"]), int(p["n_factors"])
        if n * T > 60_000:
            raise ApiError(f"n_assets x n_obs = {n * T} exceeds 60000")
        rng = np.random.default_rng(10_000 + int(p["seed"]))
        mu_vec = p["mean_daily"] + p["mean_dispersion"] * rng.standard_normal(n)
        sim = cc.simulate_factor_returns(T, n, k, int(p["seed"]), p["tails"], 5.0, 1.0, mean=mu_vec)
        names = [f"S{i + 1}" for i in range(n)]
        R = pd.DataFrame(sim["returns"], columns=names, index=pd.bdate_range("2015-01-01", periods=T))
        adv_rng = np.random.default_rng(20_000 + int(p["seed"]))
        adv = pd.Series(np.exp(adv_rng.normal(np.log(2e7), 0.8, n)), index=names)
        return Ctx("simulated", R, f"{SIM_GRID_NOTE} {T} days of {n} assets, {k} factors, {p['tails']} tails, seed {p['seed']}.", {"mu_daily": pd.Series(mu_vec, index=names), "cov_daily": pd.DataFrame(sim["true_cov"], index=names,
                   columns=names)}, adv, "ASSUMED average daily dollar volumes (lognormal around $20m, seeded): the simulated world has no volume", {}, {"n_assets": n, "n_obs": T})
    if src == "platform":
        px, info = platform_prices(app, min_assets=min_assets, min_days=300)
        default = [t for t in ["SPY", "EFA", "EEM", "IEF", "TLT", "GLD", "DBC", "VNQ"] if t in px.columns] or list(px.columns[:8])
        tick = split_names(p.get("tickers", ""), MAX_ASSETS) if p.get("tickers", "").strip() else default
        tick = [t.upper() for t in tick]
        missing = [t for t in tick if t not in px.columns]
        if missing:
            raise ApiError(f"no bundled price series for {missing}; the platform holds {sorted(px.columns)}")
        if len(set(tick)) != len(tick) or len(tick) < min_assets:
            raise ApiError(f"choose {min_assets} to {MAX_ASSETS} distinct tickers")
        R = px[tick].pct_change().dropna(how="any").iloc[-int(p["n_obs"]):]
        if len(R) < 120:
            raise ApiError("fewer than 120 usable days")
        adv, note, groups = None, "", {}
        try:
            bundle = app.builder.default_bundle()
            if bundle.volume is not None:
                dv = (bundle.volume[tick] * bundle.prices[tick]).reindex(R.index).iloc[-63:].mean()
                adv, note = dv, "average dollar volume of the last 63 days of the window (bundled volume x price)"
            groups = {t: str(bundle.asset_class.get(t, "other")) for t in tick}
        except Exception:                                                                 # noqa: BLE001 - volume and classes are optional context
            pass
        return Ctx("platform", R, f"HISTORICAL: {len(tick)} bundled ETFs, {R.index[0].date()} to {R.index[-1].date()} ({len(R)} days; train and validation segments of the default plan, the protected test segment starting "
                   f"{info['protected_segments_start']} is not read).", None, adv, note, groups, info)
    if src == "user_file":
        R = parse_returns(p.get("returns_text", ""), p.get("columns_text", ""))
        return Ctx("user_file", R, f"Your {R.shape[0]} x {R.shape[1]} returns table.", None, None, "", {}, {})
    raise ApiError("source must be simulated, platform or user_file")


ALPHA_ORIGINS = ["historical", "simulated", "typed"]
ALPHA_FIELDS = [
    Fld("alpha_text", "External alpha: cross-sectional z-scores 'SPY:1.2, TLT:-0.4' (every asset of the book, as of the date below)", "text", "", hi=4000, show=("mu_method", ["external"]),
        help="a signal's standardised cross-section, e.g. handed over from the Alpha Lab; expected return per holding horizon = IC x asset volatility x z (Grinold-Kahn)"),
    Fld("alpha_asof", "Date the signal was known (YYYY-MM-DD, required)", "text", "", hi=10, show=("mu_method", ["external"]),
        help="point-in-time: the moments are estimated on data up to this date only; a date after the last day of the window is refused"),
    Fld("alpha_ic", "Information coefficient assumed", "number", 0.02, 0.0, 0.5, show=("mu_method", ["external"]), help="the scale of the signal: a stated assumption, not a measurement of this book"),
    Fld("alpha_origin", "What the signal is", "select", "typed", options=ALPHA_ORIGINS, show=("mu_method", ["external"]), help="historical: computed from platform prices; simulated: from a seeded world; typed: numbers you wrote. A LABEL ONLY, NOT VERIFIED: this lab checks no panel token, so 'historical' is whatever you choose to write (only the Alpha Lab verifies a Fundamentals Lab panel token). Labelled in the result; none of them is evidence of alpha."),
    Fld("alpha_ref", "Reference of the request that produced the signal (optional label)", "text", "", hi=40, show=("mu_method", ["external"])),
]


def external_alpha(ctx: Ctx, p: dict) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """The expected returns of an externally supplied signal, strictly typed and point-in-time: ``(returns up to the signal date, mu per horizon, notes)``."""
    text_ = str(p.get("alpha_text", ""))
    asof_text = str(p.get("alpha_asof", "")).strip()
    if not text_.strip():
        raise ApiError("mu_method 'external' needs alpha_text: z-scores as 'NAME:value' pairs for every asset of the book")
    if not asof_text:
        raise ApiError("mu_method 'external' needs alpha_asof (YYYY-MM-DD): the date the signal was known; a signal without a date cannot be checked against the data window")
    try:
        asof = as_timestamp(datetime.date.fromisoformat(asof_text))
    except ValueError:
        raise ApiError("alpha_asof must be a date written YYYY-MM-DD") from None
    R = ctx.returns
    if not isinstance(R.index, pd.DatetimeIndex):
        raise ApiError("an external alpha needs dated returns; your own table (user_file) has no dates, so the signal could not be checked against the window")
    if asof > R.index[-1]:
        raise ApiError(f"the signal is dated {asof.date()}, after the last day of the data window ({R.index[-1].date()}): that would be information from the future")
    win = R.loc[:asof]
    if len(win) < 120:
        raise ApiError(f"only {len(win)} days of the window end on or before {asof.date()}; at least 120 are needed")
    z = {}
    for name, val in _parse_pairs(text_, list(R.columns), "alpha_text"):
        name = name.strip()
        if name in z:
            raise ApiError(f"alpha_text names {name!r} twice")
        try:
            v = float(val)
        except ValueError:
            raise ApiError(f"alpha_text: {val!r} for {name!r} is not a number") from None
        if not math.isfinite(v) or abs(v) > 8.0:
            raise ApiError(f"alpha_text: the z-score of {name!r} must be a finite number within +-8")
        z[name] = v
    unknown = [n for n in z if n not in R.columns]
    missing = [n for n in R.columns if n not in z]
    if missing:
        raise ApiError(f"alpha_text has no value for {missing}: every asset of the book needs one (no asset is given a silent zero)")
    notes = [f"EXTERNAL ALPHA ({p.get('alpha_origin', 'typed')}{', ' + str(p['alpha_ref']) if p.get('alpha_ref') else ''}): expected return per horizon = IC {float(p['alpha_ic']):g} x volatility x z-score, signal dated {asof.date()}; "
             f"covariance estimated on {len(win)} days up to that date. It is an input assumption of this book, not evidence that the signal earns anything."]
    if unknown:
        notes.append(f"the signal also named {unknown}, which are not in this book and were not used")
    vol = win.std() * math.sqrt(int(p["horizon"]))
    mu = float(p["alpha_ic"]) * vol * pd.Series(z).reindex(R.columns)
    return win, mu, notes


def make_inputs(ctx: Ctx, p: dict, mu_given: pd.Series | None = None) -> M.Inputs:
    n = len(ctx.returns.columns)
    w0 = pd.Series(1.0 / n if p.get("start_book") == "equal" else 0.0, index=ctx.returns.columns)
    try:
        if p.get("mu_method") == "external" and mu_given is None:
            win, mu, notes = external_alpha(ctx, p)
            inp = M.estimate_inputs(win, int(p["horizon"]), p["cov_method"], "given", mu_given=mu, w0=w0)
            inp.notes.extend(notes)
            return inp
        return M.estimate_inputs(ctx.returns, int(p["horizon"]), p["cov_method"], p["mu_method"] if mu_given is None else "given", mu_given=mu_given, w0=w0)
    except ValueError as error:
        raise ApiError(str(error)) from None


def _parse_pairs(text_: str, assets: list, what: str) -> list[tuple[str, float]]:
    out = []
    for part in [x for x in re.split(r"[;,]", text_) if x.strip()]:
        if ":" not in part:
            raise ApiError(f"{what}: write NAME:value pairs separated by ',' (got {part.strip()!r})")
        name, val = part.rsplit(":", 1)
        out.append((name.strip(), val.strip()))
    return out


def parse_views(text_: str, assets: list) -> list | None:
    """``"SPY-TLT:0.01, GLD:0.02"``: ``A-B:q`` is 'A outperforms B by q over the horizon', ``A:q`` is an absolute view."""
    if not text_.strip():
        return None
    views = []
    for name, val in _parse_pairs(text_, assets, "views"):
        try:
            q = float(val)
        except ValueError:
            raise ApiError(f"view {name!r}: {val!r} is not a number") from None
        if not math.isfinite(q) or abs(q) > 1.0:
            raise ApiError("a view is a return over the horizon between -1 and 1")
        name = name.strip()
        if name in assets:                                                                  # an absolute view on one asset (the whole text is a name, even one with a '-')
            w = {name: 1.0}
        else:
            splits = [(name[:i].strip(), name[i + 1:].strip()) for i, ch in enumerate(name) if ch == "-"]
            pairs = [(a, b) for a, b in splits if a in assets and b in assets]
            if not pairs:
                raise ApiError(f"view {name!r} names an asset that is not in the universe {assets}")
            a, b = pairs[0]
            if a == b:
                raise ApiError(f"view {name!r} compares an asset with itself: its two legs cancel and it says nothing; name two different assets (A-B)")
            w = {a: 1.0, b: -1.0}
        views.append({"weights": w, "q": q})
    return views


def parse_factor_bands(text_: str) -> list:
    """``"Mkt-RF:0.3:0.9, SMB:-0.3:0.3"`` -> ``[("Mkt-RF", 0.3, 0.9), ("SMB", -0.3, 0.3)]``: distinct known factors, finite bounds with lo <= hi."""
    from ..portfolio.engine.factors import FACTOR_NAMES

    out, seen = [], set()
    parts = [x for x in text_.split(",") if x.strip()]
    if not 1 <= len(parts) <= len(FACTOR_NAMES):
        raise ApiError(f"factor bands: give 1 to {len(FACTOR_NAMES)} entries name:lo:hi")
    for part in parts:
        f = [x.strip() for x in part.split(":")]
        if len(f) != 3:
            raise ApiError(f"factor band {part.strip()!r}: write name:lo:hi")
        if f[0] not in FACTOR_NAMES or f[0] in seen:
            raise ApiError(f"factor band {part.strip()!r}: the factor must be a distinct one of {list(FACTOR_NAMES)}")
        try:
            lo, hi = float(f[1]), float(f[2])
        except ValueError:
            raise ApiError(f"factor band {part.strip()!r}: the bounds must be numbers") from None
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi or max(abs(lo), abs(hi)) > 10:
            raise ApiError(f"factor band {part.strip()!r}: need finite bounds with lo <= hi, both within +-10")
        seen.add(f[0])
        out.append((f[0], lo, hi))
    return out


def parse_budget(text_: str, assets: list) -> dict | None:
    if not text_.strip():
        return None
    out = {}
    for name, val in _parse_pairs(text_, assets, "risk budget"):
        if name not in assets:
            raise ApiError(f"risk budget names {name!r}, which is not in the universe {assets}")
        try:
            v = float(val)
        except ValueError:
            raise ApiError(f"risk budget {name!r}: {val!r} is not a number") from None
        if not math.isfinite(v) or v < 0:
            raise ApiError("risk budgets are non-negative numbers")
        out[name] = v
    if sum(out.values()) <= 0:
        raise ApiError("risk budgets sum to zero")
    return out


def make_constraints(ctx: Ctx, inp: M.Inputs, p: dict) -> core.EngineConstraints:
    c = core.EngineConstraints(min_weight=float(p["min_weight"]), max_weight=float(p["max_weight"]), gross_leverage=float(p["gross_max"]),
                               net_exposure=float(p["net_target"]) if p["net_mode"] == "equal" else None, max_turnover=float(p["max_turnover"]) if p.get("use_turnover") else None,
                               long_only=float(p["min_weight"]) >= 0.0)
    if c.min_weight > c.max_weight:
        raise ApiError("the minimum weight exceeds the maximum weight")
    return c


def estimated_seconds_inputs(n_assets: int, n_obs: int, cov_method: str) -> float:
    return 0.05 + 0.002 * n_assets + n_obs * n_assets * 2e-7 + (0.6 if cov_method in ("bayes_niw", "factor_informed", "nonlinear_shrinkage") else 0.0)


# ------------------------------------------------------------------------------------------------------------------ result blocks
def _cell(v):
    return None if v is None else (float(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) and math.isfinite(float(v)) else v)


def weights_block(res: dict, inp: M.Inputs, ctx: Ctx, title: str = "Weights") -> list:
    """Weights, risk shares and expected-return contributions, and the bar chart of the weights."""
    w = res["weights"]
    mc = an.marginal_contributions(w, inp.mu, inp.cov, risk_aversion=0.0)
    df = pd.DataFrame({"weight": w, "risk share": mc["risk_share"], "MCR (per unit)": mc["mcr"], "return contribution": mc["return_contribution"]})
    return [bars(title, list(w.index), w.to_numpy(), "weights as fractions of capital; negative = short"), df_table(title + ": detail", df, "asset", "risk share = contribution to portfolio volatility / volatility (they sum to 100%)")]


def book_blocks(res: dict, inp: M.Inputs, ctx: Ctx, params: dict) -> tuple[list, list]:
    """The blocks every allocation reply carries: status, weights, book summary, certificate, shadow prices, constraint check, method details. Returns ``(blocks, warnings)``."""
    blocks, warns = [], []
    if res["weights"] is None:
        why = res.get("reason") or res["status"]
        blocks.append(text(f"No book: {res['status']}. {why}", "warn"))
        inf = res.get("infeasibility") or (res.get("details") or {}).get("infeasibility")
        if inf and inf.get("computed"):
            blocks.append(kv("Diagnosis of the infeasible constraints", {"total violation to repair": inf["total_violation"], **{f"family {k}": v for k, v in inf["by_family"].items()}}, inf.get("note")))
            if inf.get("rows"):
                blocks.append(table("Constraints that cannot be met together", ["family", "constraint", "violation"], [[r["family"], r["constraint"], r["violation"]] for r in inf["rows"]]))
        return blocks, [f"{res['status']}: {why}"]
    blocks += weights_block(res, inp, ctx)
    comp = res.get("components", {})
    blocks.append(kv("Book summary (per holding horizon, fractions of capital)", {k: comp.get(k) for k in ("expected_return", "volatility", "variance_penalty", "trading_cost", "impact_cost", "borrow_cost", "utility", "gross", "net", "turnover")}))
    if ctx.truth is not None:
        h = inp.horizon
        mu_t, cov_t = ctx.truth["mu_daily"] * h, ctx.truth["cov_daily"] * h
        w = res["weights"]
        ra = float(params.get("risk_aversion", 5.0))
        tu = core.utility_parts(w.to_numpy(), core.Objective(cov=cov_t, mu=mu_t, risk_aversion=ra, w0=inp.w0, linear_cost=float(params.get("cost_bps", 0.0)) * 1e-4), inp.w0.reindex(w.index).to_numpy(), list(w.index))
        orc = core.solve(core.Objective(cov=cov_t, mu=mu_t, risk_aversion=ra, w0=inp.w0, linear_cost=float(params.get("cost_bps", 0.0)) * 1e-4), make_constraints(ctx, inp, params))
        d = {"true_expected_return": tu["expected_return"], "true_volatility": tu["volatility"], "true_utility": tu["utility"]}
        if orc.status == "optimal":
            d.update(oracle_utility=orc.utility, estimation_loss=orc.utility - tu["utility"], oracle_l1_distance=float(0.5 * (orc.weights - w).abs().sum()))
        blocks.append(kv("Against the TRUTH of the simulated world", d, "the oracle is the mean-variance optimum under the true mean and covariance with the same constraints, risk aversion and costs; for methods whose objective is not mean-variance (hierarchical, CVaR, drawdown, distributional) the loss is relative to that benchmark and is not their own optimality gap"))
    cert = res.get("kkt")
    if cert:
        blocks.append(kv("Optimality certificate (KKT conditions recomputed from the returned point)", {**cert, **{f"solver {k}": v for k, v in (res.get("solver") or {}).items() if k in ("method", "iterations", "seconds", "n_variables", "n_rows")}},
                         "stationarity, primal feasibility and complementarity are scaled by the problem's own scale"))
    if res.get("binding"):
        blocks.append(table("Binding constraints and shadow prices", ["family", "constraint", "side", "shadow price", "identified?"], [[b["family"], b["constraint"], b["side"], b["multiplier"], "NO: split of a sum" if b.get("non_unique") else "yes"] for b in res["binding"]],
                            "shadow price = derivative of the optimal utility with respect to that limit; where limits duplicate each other the individual values are an arbitrary split and only a sum is identified (below)"))
        for g in ((res.get("solver") or {}).get("dependent_groups") or []):
            blocks.append(text(g["note"] + (f" (identified sum of the two: {g['identified_sum']:.6g})" if "identified_sum" in g else ""), "warn"))
        if (res.get("solver") or {}).get("dependent_groups"):
            warns.append("some active limits duplicate each other: their individual shadow prices are not identified (see the note under the table)")
    cc_ = res.get("constraint_check")
    if cc_:
        blocks.append(kv("Constraint satisfaction of the returned book (largest violation by family)", {**cc_["by_family"], "feasible": cc_["feasible"]}))
        if not cc_["feasible"]:
            warns.append("this method's book breaches the limits: " + "; ".join(f"{b['constraint']} by {b['violation']:.3g}" for b in cc_["breaches"][:3]) + " (reported, not repaired)")
    for k, v in (res.get("details") or {}).items():
        if isinstance(v, pd.Series):
            blocks.append(table(k.replace("_", " "), ["asset", "value"], [[a, _cell(x)] for a, x in v.items()]))
    flat = {k: v for k, v in (res.get("details") or {}).items() if not isinstance(v, (pd.Series, pd.DataFrame, np.ndarray, list)) or (isinstance(v, list) and len(v) <= 6)}
    flat = {k: v for k, v in flat.items() if not isinstance(v, dict) or len(v) <= 30}
    if flat:
        blocks.append(kv("Method details", flat))
    return blocks, warns


def reading(res: dict, name: str) -> str:
    if res["weights"] is None:
        return f"{name}: {res['status']}."
    c = res["components"]
    return (f"{name}: expected return {c['expected_return']:.4%}, volatility {c['volatility']:.4%} per horizon; gross {c['gross']:.2f}, net {c['net']:.2f}; "
            f"{'certified optimal (KKT)' if (res.get('kkt') or {}).get('ok') else 'a heuristic or scenario book (no QP certificate)'}.")
