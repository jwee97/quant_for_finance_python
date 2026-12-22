"""Request declarations and result builders of the portfolio engine API (MASTER_SPEC section 18), over the tested modules in ``src/portfolio/engine``.

Tabs: ``construct`` (one method per kind: mean-variance, Black-Litterman, Bayesian, HRP, HERC, NCO, risk parity, robust, uncertainty-aware, CVaR, drawdown, Wasserstein DRO, distributional, regime, model
uncertainty), ``constraints`` (the full constraint pack: turnover, liquidity, borrow, leverage, margin, factor exposure, groups; capacity), ``dynamic`` (multi-period plans, dynamic risk budgets, drawdown
control), ``analytics`` (marginal contributions, sensitivities, stress), ``alpha`` (combination of return forecasts), ``validate`` (walk-forward out-of-sample comparison with multiple-testing control, the
feasibility and numerical-stability audit, asset-class support).
"""

from __future__ import annotations

import dataclasses
import numpy as np
import pandas as pd

from ..ml import allocation as mla
from ..portfolio.engine import alpha as al
from ..portfolio.engine import analytics as an
from ..portfolio.engine import core
from ..portfolio.engine import distributional as dist
from ..portfolio.engine import evaluate as ev
from ..portfolio.engine.factors import estimate_loadings, french_factors
from ..portfolio.engine import instruments as ins
from ..portfolio.engine import methods as M
from ..portfolio.engine import multiperiod as mp
from ..portfolio.engine import regime as rg
from ..portfolio.engine import scenario as scen
from .alpha_ml_common import Fld, Kind, Result, bars, df_table, kv, line, table, text
from .api import ApiError
from .portfolio_engine_integration import (ASOF_FIELD, RATES_FIELDS, REGIME_PATH_FIELDS, SYSTEMIC_FIELDS, apply_systemic_caps, distribution_contracts, external_regime_path, run_rates, systemic_cap_block)
from .integration_inputs import parse_asset_caps
from .portfolio_engine_common import (ALPHA_FIELDS, COV_CHOICES, CONSTRAINTS, DATA, ESTIMATION, MAX_ASSETS, Ctx, book_blocks, estimated_seconds_inputs, load, make_constraints, make_inputs, parse_budget, parse_factor_bands, parse_views,
                                      reading)

COMMON = DATA + ESTIMATION + CONSTRAINTS
ROWS_OF = {"mean_variance": ("S18.0.01",), "min_variance": ("S18.0.01",), "max_sharpe": ("S18.0.01",), "black_litterman": ("S18.0.02",), "bayesian": ("S18.0.03",), "hrp": ("S18.0.04",), "herc": ("S18.0.04",),
           "nco": ("S18.0.05",), "risk_parity": ("S18.0.06",), "robust": ("S18.0.07",), "dro_cvar": ("S18.0.08",), "cvar": ("S18.0.09",), "cdar": ("S18.0.10",), "maxdd": ("S18.0.10",),
           "uncertainty_aware": ("S18.0.11",), "distributional": ("S18.0.12",), "regime": ("S18.0.13",), "model_uncertainty": ("S18.0.23",)}
LABEL = {"mean_variance": "Mean-variance", "min_variance": "Minimum variance", "max_sharpe": "Efficient frontier and maximum Sharpe", "black_litterman": "Black-Litterman", "bayesian": "Bayesian allocation",
         "hrp": "Hierarchical risk parity", "herc": "Hierarchical equal risk contribution", "nco": "Nested clustered optimisation", "risk_parity": "Risk parity and risk budgeting", "robust": "Robust optimisation",
         "uncertainty_aware": "Uncertainty-aware construction", "cvar": "CVaR optimisation", "cdar": "Conditional drawdown at risk", "maxdd": "Maximum-drawdown minimisation",
         "dro_cvar": "Distributionally robust (Wasserstein) CVaR", "distributional": "Distributional (expected-utility) optimisation", "regime": "Regime-conditioned allocation", "model_uncertainty": "Model uncertainty"}
SUMMARY = {
    "mean_variance": "maximise mu'w - (lambda/2) w'Sigma w - costs under the constraint pack, certified by the KKT conditions",
    "min_variance": "the global minimum-variance book: uses no expected returns at all", "max_sharpe": "the constrained frontier by sweeping lambda and the maximum-Sharpe point on it (a plug-in, in-sample figure)",
    "black_litterman": "equilibrium returns from a reference book, views (typed, or an example trailing-return signal), posterior mean, constrained optimisation",
    "bayesian": "normal-inverse-Wishart posterior: the mean over posterior draws of the constrained optimum, with the spread of the draws",
    "hrp": "Hierarchical risk parity: tree clustering, quasi-diagonalisation, recursive bisection; a heuristic book, checked against the limits",
    "herc": "Hierarchical equal risk contribution on a Ward tree", "nco": "Nested clustered optimisation: optimise inside clusters, then between them",
    "risk_parity": "weights whose risk contributions equal a budget (equal by default), exact unconstrained",
    "robust": "worst case over a box and/or an estimation ellipsoid for the expected return, and an inflated covariance", "uncertainty_aware": "charges each forecast for its standard error (box) and for the sampling ellipsoid",
    "cvar": "minimise the Rockafellar-Uryasev CVaR of historical scenarios (a linear programme) under the constraint pack", "cdar": "minimise the conditional drawdown at risk of the scenario path (time-ordered rows)",
    "maxdd": "minimise the maximum drawdown of the scenario path", "dro_cvar": "minimise the worst-case CVaR over a Wasserstein ball around the empirical distribution (cutting planes)",
    "distributional": "maximise the sample expected utility of scenarios from a predictive distribution (CRRA or exponential) by SQP", "regime": "moments conditional on filtered hidden-Markov regime probabilities, mixed by the one-step regime forecast",
    "model_uncertainty": "allocate across candidate estimators of the moments: average, maximin or minimax regret"}
SPECIFIC = {
    "max_sharpe": [Fld("risk_free", "Risk-free return over the horizon", "number", 0.0, -0.05, 0.1)],
    "black_litterman": [Fld("tau", "tau (uncertainty of the equilibrium)", "number", 0.05, 0.001, 1.0), Fld("view_confidence", "View confidence (example signal views)", "number", 0.3, 0.01, 10.0),
                        Fld("signal_lookback", "Example-signal lookback (days)", "int", 126, 20, 500), Fld("view_spread", "Example-signal view spread", "number", 0.03, 0.001, 0.2),
                        Fld("market_risk_aversion", "Risk aversion of the reverse optimisation", "number", 2.5, 0.1, 20.0),
                        Fld("views_text", "Your views: 'SPY-TLT:0.01, GLD:0.02' (A-B: A beats B by q over the horizon; blank: the example signal)", "text", "", hi=300)],
    "bayesian": [Fld("nu0", "Prior strength nu0 (days of data)", "number", 126.0, 30.0, 2000.0), Fld("n_draws", "Posterior draws", "int", 60, 10, 200)],
    "hrp": [Fld("linkage", "Linkage", "select", "single", options=["single", "complete", "average", "ward"])], "herc": [Fld("linkage", "Linkage", "select", "ward", options=["single", "complete", "average", "ward"])],
    "nco": [Fld("objective", "Objective inside and between clusters", "select", "min_variance", options=["min_variance", "max_sharpe", "risk_parity"]), Fld("n_clusters", "Clusters (0: by silhouette)", "int", 0, 0, 8)],
    "risk_parity": [Fld("budget_text", "Risk budget 'SPY:2, TLT:1' (blank: equal)", "text", "", hi=300), Fld("constrained", "Respect the position limits (SLSQP; the share error is reported)", "check", False)],
    "robust": [Fld("box_z", "Box half-width in standard errors of the mean", "number", 1.0, 0.0, 4.0), Fld("ellipsoid_level", "Estimation-ellipsoid confidence (0: none)", "number", 0.0, 0.0, 0.99),
               Fld("cov_eps", "Covariance inflation eps (long-only books)", "number", 0.0, 0.0, 1.0)],
    "uncertainty_aware": [Fld("z", "Penalty in standard errors", "number", 1.0, 0.0, 4.0), Fld("level", "Estimation-ellipsoid confidence (0: none)", "number", 0.0, 0.0, 0.99)],
    "cvar": [Fld("alpha", "CVaR level", "number", 0.95, 0.5, 0.995), Fld("return_weight", "Weight on expected return (0: pure risk minimisation)", "number", 0.0, 0.0, 100.0), Fld("max_scenarios", "Scenarios (most recent)", "int", 1500, 100, 2500)],
    "cdar": [Fld("alpha", "CDaR level", "number", 0.95, 0.5, 0.995), Fld("return_weight", "Weight on expected return", "number", 0.0, 0.0, 100.0), Fld("max_scenarios", "Scenario days (most recent, time order)", "int", 500, 100, 1000)],
    "maxdd": [Fld("return_weight", "Weight on expected return", "number", 0.0, 0.0, 100.0), Fld("max_scenarios", "Scenario days (most recent, time order)", "int", 500, 100, 1000)],
    "dro_cvar": [Fld("alpha", "CVaR level", "number", 0.95, 0.5, 0.995), Fld("eps", "Wasserstein radius (in return units per scenario)", "number", 0.001, 0.0, 0.05), Fld("return_weight", "Weight on expected return", "number", 0.0, 0.0, 100.0),
                 Fld("max_scenarios", "Scenarios (most recent)", "int", 800, 100, 1500)],
    "distributional": [Fld("utility", "Utility", "select", "crra", options=["crra", "exponential"]), Fld("param", "Risk aversion of the utility", "number", 5.0, 0.1, 50.0),
                       Fld("scenarios", "Scenario generator", "select", "student_t_copula", options=["student_t_copula", "historical", "density_forecast"], help="density_forecast: the predictive density of a src/distributional model fitted on the window only, joined by a Gaussian copula"),
                       Fld("density_model", "Density model (density_forecast)", "select", "vol_scaled_normal", options=["constant_normal", "vol_scaled_normal", "bayes_linear", "historical", "linear_qr", "dboost_normal"], show=("scenarios", ["density_forecast"])), Fld("n_scenarios", "Scenarios (copula)", "int", 3000, 500, 8000),
                       Fld("center", "Scenario means", "select", "inputs", options=["inputs", "sample"], help="inputs: shifted to the expected returns chosen above; sample: left as in the window"), ASOF_FIELD],
    "regime": [Fld("mode", "Allocation", "select", "mixture", options=["mixture", "blend", "current"]), Fld("n_states", "Regimes", "int", 2, 2, 3), Fld("use_means", "Use regime-conditional means (else zero)", "check", False), ASOF_FIELD] + REGIME_PATH_FIELDS,
    "model_uncertainty": [Fld("criterion", "Criterion", "select", "maximin", options=["maximin", "minimax_regret", "average"])],
}


def _method_params(mid: str, p: dict, inp: M.Inputs) -> dict:
    kw = {k: p[k] for k in p if k in {f.key for f in SPECIFIC.get(mid, [])}}
    kw["risk_aversion"] = float(p["risk_aversion"])
    kw["linear_cost"] = float(p["cost_bps"]) * 1e-4
    if mid == "black_litterman":
        kw["views"] = parse_views(kw.pop("views_text", ""), inp.assets)
    if mid == "risk_parity":
        kw["budget"] = parse_budget(kw.pop("budget_text", ""), inp.assets)
    if mid == "nco":
        kw["n_clusters"] = kw.pop("n_clusters") or None
    if mid == "regime":
        kw["external_path"] = p.get("_regime_path")
    if mid in ("robust", "uncertainty_aware") and "ellipsoid_level" in kw:
        kw["ellipsoid_level"] = float(kw["ellipsoid_level"])
    return kw


def _cost_seconds(mid: str, p: dict) -> float:
    n = int(p.get("n_assets", 10)) if p.get("source", "simulated") == "simulated" else 8
    T = int(p.get("n_obs", 750))
    base = estimated_seconds_inputs(n, T, p.get("cov_method", "sample"))
    scale = (n / 10.0) ** 2
    extra = {"bayesian": 0.02 * p.get("n_draws", 60) * scale, "regime": 1.5 + 4.0 * T / 750.0 * (1 + (p.get("n_states", 2) - 2)), "cvar": 0.2 + p.get("max_scenarios", 1500) * n * 4e-6,
             "cdar": 0.3 + p.get("max_scenarios", 500) ** 1.6 * 3e-5 * (n / 10), "maxdd": 0.3 + p.get("max_scenarios", 500) ** 1.6 * 3e-5 * (n / 10), "dro_cvar": 1.0 + p.get("max_scenarios", 800) * n * 2.5e-4,
             "distributional": 1.0 + p.get("n_scenarios", 3000) * n * n * 1e-5 + (n * {"dboost_normal": 0.6, "linear_qr": 0.8}.get(p.get("density_model"), 0.05) * 1.5 if p.get("scenarios") == "density_forecast" else 0.0), "model_uncertainty": 3.0 * scale + 3.0, "max_sharpe": 0.5 * scale, "herc": 0.3, "robust": 0.3 * scale,
             "uncertainty_aware": 0.3 * scale}.get(mid, 0.1)
    return base + extra * 2.0


def run_construct(mid: str):
    def run(app, p):
        ctx = load(app, p)
        inp = make_inputs(ctx, p)
        cons = make_constraints(ctx, inp, p)
        extra_notes, data = [], {}
        if mid == "regime":
            path, extra_notes = external_regime_path(ctx, p, int(p["n_states"]) if p.get("regime_path_text", "").strip() else None)
            p = {**p, "_regime_path": path}
        res = M.run(mid, inp, cons, **_method_params(mid, p, inp))
        blocks, warns = book_blocks(res, inp, ctx, p)
        if mid == "distributional":
            data = {"contracts": distribution_contracts(res, inp, ctx, p)}
        if mid == "max_sharpe" and res.get("details", {}).get("frontier"):
            f = res["details"]["frontier"]
            blocks.insert(0, line("Constrained efficient frontier (per horizon)", [r["volatility"] for r in f], {"expected return": [r["expected_return"] for r in f]}, "volatility"))
        if mid == "black_litterman":
            d = res.get("details", {})
            if "equilibrium_return" in d:
                blocks.insert(1, table("Equilibrium and posterior expected returns", ["asset", "equilibrium", "posterior"], [[a, float(d["equilibrium_return"][a]), float(d["posterior_return"][a])] for a in inp.assets]))
        notes = list(inp.notes) + extra_notes
        if ctx.source == "platform":
            notes.append("HISTORICAL data, train and validation segments only: an allocation here is a description of the sample, not a forecast of its future performance.")
        return Result(blocks, ctx.source, ctx.description, reading(res, LABEL[mid]), warns + ([] if res["status"] in ("optimal",) else [f"status {res['status']}"]), notes, data)
    return run


EXTERNAL_ALPHA_KINDS = ('mean_variance', 'max_sharpe', 'robust')


def _construct_kinds() -> list:
    out = []
    for mid in ["mean_variance", "min_variance", "max_sharpe", "black_litterman", "bayesian", "hrp", "herc", "nco", "risk_parity", "robust", "uncertainty_aware", "cvar", "cdar", "maxdd", "dro_cvar",
                "distributional", "regime", "model_uncertainty"]:
        fields = COMMON + SPECIFIC.get(mid, [])
        if mid in EXTERNAL_ALPHA_KINDS:                                                  # an externally supplied, dated signal may drive the expected returns of these books (make_inputs checks it)
            fields = [dataclasses.replace(f, options=list(f.options) + ["external"], help=f.help + " external: a dated signal's z-scores scaled by an assumed IC (fields below)") if f.key == "mu_method" else f for f in fields] + ALPHA_FIELDS
        out.append(Kind(mid, LABEL[mid], ROWS_OF[mid], fields, run_construct(mid), (lambda mid: (lambda p: _cost_seconds(mid, p)))(mid), SUMMARY[mid]))
    return out


# ===================================================================================================================== constraints
CONSTRAINT_PACK = [
    Fld("use_liquidity", "Liquidity: position and trade limits against average daily volume", "check", False),
    Fld("capital", "Capital of the book (currency)", "number", 1e7, 1e4, 1e12, show=("use_liquidity", [True])),
    Fld("max_adv_share", "Largest position as a share of one day's volume", "number", 0.05, 0.0001, 1.0, show=("use_liquidity", [True])),
    Fld("max_participation", "Largest trade as a share of one day's volume", "number", 0.1, 0.0001, 1.0, show=("use_liquidity", [True])),
    Fld("use_borrow", "Borrow: short availability and cost", "check", False),
    Fld("short_available", "Largest short per name (fraction of capital)", "number", 0.1, 0.0, 1.0, show=("use_borrow", [True])),
    Fld("max_short_total", "Largest total short book", "number", 0.3, 0.0, 2.0, show=("use_borrow", [True])),
    Fld("borrow_bps", "Borrow cost (annual bp on the short book)", "number", 50.0, 0.0, 3000.0, show=("use_borrow", [True])),
    Fld("use_beta", "Factor exposure: market-beta band", "check", False),
    Fld("beta_lo", "Beta lower bound", "number", 0.0, -3.0, 3.0, show=("use_beta", [True])), Fld("beta_hi", "Beta upper bound", "number", 0.8, -3.0, 3.0, show=("use_beta", [True])),
    Fld("use_factors", "Factor exposure: Fama-French loadings (platform data)", "check", False),
    Fld("factor_bands", "Bands 'Mkt-RF:0.2:0.8, SMB:-0.2:0.2' (name:lo:hi; names from Mkt-RF, SMB, HML, RMW, CMA, Mom)", "text", "Mkt-RF:0.3:0.9, SMB:-0.3:0.3", hi=200, show=("use_factors", [True])),
    Fld("use_margin", "Margin: sum of margin_rate x |w| within a budget", "check", False),
    Fld("margin_rate", "Margin rate (fraction of exposure)", "number", 0.2, 0.01, 1.0, show=("use_margin", [True])), Fld("margin_budget", "Margin budget (fraction of capital)", "number", 0.5, 0.01, 3.0, show=("use_margin", [True])),
    Fld("use_groups", "Group cap per asset class (platform data)", "check", False), Fld("group_cap", "Largest net weight of a group", "number", 0.5, 0.05, 3.0, show=("use_groups", [True])),
] + SYSTEMIC_FIELDS


def build_pack(ctx: Ctx, inp: M.Inputs, p: dict) -> tuple[core.EngineConstraints, dict, list]:
    c = make_constraints(ctx, inp, p)
    assets = inp.assets
    notes, extra = [], {}
    if p.get("use_liquidity"):
        if ctx.adv is None:
            raise ApiError("no volume data for this source: liquidity limits need the average daily dollar volume (use the platform source or the simulated world with its assumed volumes)")
        c.adv = {a: float(ctx.adv[a]) for a in assets}
        c.capital, c.max_adv_share, c.max_participation = float(p["capital"]), float(p["max_adv_share"]), float(p["max_participation"])
        notes.append("liquidity: " + ctx.adv_note)
    if p.get("use_borrow"):
        c.short_available = {a: float(p["short_available"]) for a in assets}
        c.max_short_total = float(p["max_short_total"])
        extra["borrow"] = float(p["borrow_bps"]) * 1e-4 * inp.horizon / 252.0
        if c.min_weight >= 0:
            notes.append("the minimum weight is not negative: the borrow limits cannot bind; set a negative minimum weight to allow shorts")
    if p.get("use_beta"):
        mkt = inp.returns.mean(axis=1)
        beta = inp.returns.apply(lambda s: float(np.cov(s, mkt)[0, 1] / np.var(mkt, ddof=1)))
        c.factor_loadings = pd.DataFrame({"market_beta": beta})
        c.factor_lower, c.factor_upper = {"market_beta": float(p["beta_lo"])}, {"market_beta": float(p["beta_hi"])}
        extra["betas"] = beta
        notes.append("market beta = regression slope on the equal-weighted average of the universe over the window (a point-in-time estimate; the window's own information only)")
    if p.get("use_factors"):
        bands = parse_factor_bands(p["factor_bands"])
        if ctx.source != "platform":
            raise ApiError("Fama-French loadings need dates that match the factor file: use the platform source (the market-beta band works on every source)")
        est = estimate_loadings(inp.returns, french_factors(), [b[0] for b in bands])
        B = est["loadings"]
        if c.factor_loadings is not None:
            B = pd.concat([c.factor_loadings, B], axis=1)
        c.factor_loadings = B
        c.factor_lower = {**(c.factor_lower or {}), **{b[0]: b[1] for b in bands}}
        c.factor_upper = {**(c.factor_upper or {}), **{b[0]: b[2] for b in bands}}
        extra["ff"] = est
        notes.append(f"Fama-French loadings: OLS of the excess return on the factors over the window's {est['n_rows']} shared dates ({est['first']} to {est['last']}) only: a point-in-time estimate (an association, with the standard errors shown), not a causal exposure")
    if p.get("use_margin"):
        c.margin_rate = {a: float(p["margin_rate"]) for a in assets}
        c.margin_budget = float(p["margin_budget"])
    if p.get("use_groups"):
        if not ctx.groups:
            raise ApiError("group caps need asset classes: use the platform source")
        c.group_map = dict(ctx.groups)
        c.group_limits = {g: float(p["group_cap"]) for g in set(ctx.groups.values())}
    if p.get("use_systemic"):
        sn, extra["systemic_rows"] = apply_systemic_caps(c, p, assets)
        notes.extend(sn)
    return c, extra, notes


def run_constrained(app, p):
    ctx = load(app, p)
    inp = make_inputs(ctx, p)
    cons, extra, notes = build_pack(ctx, inp, p)
    res = M.run("mean_variance", inp, cons, risk_aversion=float(p["risk_aversion"]), linear_cost=float(p["cost_bps"]) * 1e-4, borrow_cost=extra.get("borrow", 0.0))
    blocks, warns = book_blocks(res, inp, ctx, p)
    if "ff" in extra:
        ff = extra["ff"]
        blocks.append(df_table("Estimated factor loadings (OLS over the window; standard errors below)", ff["loadings"], "asset"))
        blocks.append(df_table("Standard errors of the loadings", ff["std_errors"], "asset"))
        if res["weights"] is not None:
            blocks.append(kv("Book factor exposures (estimated loadings)", {k: float(ff["loadings"][k] @ res["weights"]) for k in ff["loadings"].columns}, "the realised exposure differs from the estimated one by the loadings' estimation error"))
    if "systemic_rows" in extra:
        blocks.append(systemic_cap_block(extra["systemic_rows"], res["weights"]))
    if "betas" in extra:
        blocks.append(table("Market beta of each asset", ["asset", "beta"], [[a, float(b)] for a, b in extra["betas"].items()]))
        if res["weights"] is not None:
            blocks.append(kv("Book beta", {"beta": float(extra["betas"] @ res["weights"])}))
    return Result(blocks, ctx.source, ctx.description, reading(res, "Constrained mean-variance"), warns, notes + list(inp.notes))


def est_constrained(p):
    return _cost_seconds("mean_variance", p) + 0.3


def run_capacity(app, p):
    if p["aum_min"] >= p["aum_max"]:
        raise ApiError("aum_min must be below aum_max: the capacity grid runs from the smallest to the largest AUM")
    ctx = load(app, p)
    inp = make_inputs(ctx, p)
    if ctx.adv is None:
        raise ApiError("capacity needs average daily volume: use the platform source or the simulated world")
    assets = inp.assets
    sigma_d = pd.Series(np.sqrt(np.diag(inp.cov.to_numpy()) / inp.horizon), index=assets)
    grid = np.geomspace(float(p["aum_min"]), float(p["aum_max"]), int(p["n_points"]))
    spec_kw = dict(risk_aversion=float(p["risk_aversion"]), cost=float(p["cost_bps"]) * 1e-4, impact=float(p["impact_y"]), long_only=float(p["min_weight"]) >= 0, gross_max=float(p["gross_max"]),
                   position_max=float(p["max_weight"]), max_participation=float(p["max_participation"]))
    rows = []
    for K in grid:
        a = mla.solve(inp.mu, inp.cov, inp.w0, mla.AllocationSpec(**spec_kw), capital=float(K), adv=ctx.adv, sigma=sigma_d)
        if a.weights is None:
            rows.append({"aum": float(K), "status": a.status})
            continue
        c = a.components
        net = c["expected_return"] - c["total_cost"]
        rows.append({"aum": float(K), "status": a.status, "gross": c["expected_return"], "costs": c["total_cost"], "net": net, "profit": net * K, "invested": float(a.weights.abs().sum()),
                     "at_participation_limit": len(a.utilization.get("trades_at_participation_limit", []))})
    ok = [r for r in rows if "net" in r]
    if not ok:
        raise ApiError("no AUM on the grid could be solved: " + (rows[0].get("status", "") if rows else ""))
    best = max(ok, key=lambda r: r["profit"])
    be = [r for r in ok if r["net"] <= 0]
    blocks = [line("Net expected return after costs against AUM (per horizon)", [np.log10(r["aum"]) for r in ok], {"gross expected return": [r["gross"] for r in ok], "costs": [r["costs"] for r in ok], "net": [r["net"] for r in ok]}, "log10 AUM"),
              line("Expected profit (currency per horizon) against AUM", [np.log10(r["aum"]) for r in ok], {"profit": [r["profit"] for r in ok]}, "log10 AUM"),
              table("Capacity grid", ["AUM", "status", "gross expected return", "costs", "net", "profit", "gross invested", "trades at the participation limit"],
                    [[r["aum"], r["status"], r.get("gross"), r.get("costs"), r.get("net"), r.get("profit"), r.get("invested"), r.get("at_participation_limit")] for r in rows]),
              kv("Capacity", {"AUM with the largest expected profit": best["aum"], "profit there": best["profit"], "net return there": best["net"],
                              "first AUM on the grid with non-positive net return": be[0]["aum"] if be else "none on this grid"},
                 "capacity is a hypothetical number: it moves with the square of the assumed impact coefficient and with the volume estimate")]
    return Result(blocks, ctx.source, ctx.description, f"The expected profit peaks near {best['aum']:.3g} of capital with a net return of {best['net']:.4%} per horizon.", [],
                  ["cost model: proportional cost plus the square-root impact law Y sigma sqrt(K/V) |d|^1.5 of src/ml/allocation (the platform holds no market-impact data: Y is an assumption)", ctx.adv_note] + list(inp.notes))


def est_capacity(p):
    return _cost_seconds("mean_variance", p) + int(p["n_points"]) * 0.15 * (int(p.get("n_assets", 10)) / 10.0) ** 2


# ===================================================================================================================== dynamic
def run_multiperiod(app, p):
    n, T = int(p["n_assets"]), int(p["periods"])
    from ..portfolio import cov_compare as cc
    sim = cc.simulate_factor_returns(400, n, 3, int(p["seed"]), "gaussian", 5.0, 1.0)
    names = [f"S{i + 1}" for i in range(n)]
    cov = pd.DataFrame(sim["true_cov"] * float(p["horizon"]), index=names, columns=names)
    rng = np.random.default_rng(int(p["seed"]) + 7)
    sign = rng.choice([-1.0, 1.0], n)
    mu0 = pd.Series(float(p["alpha0"]) * sign * rng.uniform(0.5, 1.5, n), index=names)
    path = pd.DataFrame([mu0.to_numpy() * float(p["phi"]) ** t for t in range(T)], columns=names)
    w0 = pd.Series(0.0, index=names)
    cons = core.EngineConstraints(min_weight=float(p["min_weight"]), max_weight=float(p["max_weight"]), gross_leverage=float(p["gross_max"]), net_exposure=None, long_only=float(p["min_weight"]) >= 0,
                                  max_turnover=float(p["max_turnover"]) if p["use_turnover"] else None)
    k = float(p["quad_cost"])
    c = float(p["cost_bps"]) * 1e-4
    joint = mp.multiperiod_qp(path, cov, cons, risk_aversion=float(p["risk_aversion"]), w0=w0, linear_cost=c, quad_cost=k)
    if joint["status"] != "optimal":
        return Result([text(f"No plan: {joint['status']}. {joint.get('reason', '')}", "warn")], "simulated", "", f"{joint['status']}", [joint.get("reason", "")], [])
    myo = mp.myopic_path(path, cov, cons, risk_aversion=float(p["risk_aversion"]), w0=w0, linear_cost=c, quad_cost=k)
    cm = cov.to_numpy()
    u_j = mp.total_utility(joint["weights"].to_numpy(), path.to_numpy(), cm, float(p["risk_aversion"]), k, c, w0.to_numpy())
    u_m = mp.total_utility(myo.to_numpy(), path.to_numpy(), cm, float(p["risk_aversion"]), k, c, w0.to_numpy())
    blocks = [kv("Plan value (total utility over the horizon, fractions of capital)", {"multi-period plan": u_j, "one-period-at-a-time (myopic)": u_m, "gain of planning": u_j - u_m, "KKT certificate ok": joint["kkt"]["ok"],
                                                                                         "largest constraint violation": joint["max_violation"]}, "the plan maximises the objective over all periods jointly, so its value cannot be below the myopic path's (checked)"),
              line("Gross exposure of the two paths", list(range(T)), {"plan": joint["weights"].abs().sum(axis=1).to_numpy(), "myopic": myo.abs().sum(axis=1).to_numpy(), "alpha scale": np.abs(path.to_numpy()).sum(axis=1) / max(np.abs(path.to_numpy()).sum(axis=1)[0], 1e-300) * joint["weights"].abs().sum(axis=1).to_numpy().max()}, "period"),
              df_table("Planned book by period", joint["weights"].round(5), "period"), df_table("Expected return path (the forecast the plan is made on)", path.round(6), "period")]
    return Result(blocks, "simulated", f"SIMULATED: {n} assets, a factor-model covariance, an expected-return path that decays by the factor phi = {p['phi']:g} per period from a random sign pattern (the plan is made on this path; whether such a path occurs is not claimed).",
                  f"The joint plan's utility is {u_j:.5f} against {u_m:.5f} for the myopic path; the gain is {u_j - u_m:.5f}.", [], ["the plan is optimal for the given forecast path; its value over myopic trading is a model-based statement, measured on simulated worlds in docs/portfolio_engine.md, not evidence about markets"])


def est_multiperiod(p):
    return 0.3 + int(p["periods"]) * int(p["n_assets"]) ** 2 * 3e-4


def run_risk_budget(app, p):
    ctx = load(app, p)
    inp = make_inputs(ctx, p)
    assets = inp.assets
    flt = rg.filtered_regimes(inp.returns, 2, seed=int(p["seed"]))
    q = flt["q"]
    vol = np.sqrt(np.diag(inp.cov.to_numpy()))
    defensive = np.argsort(vol)[: max(1, len(vol) // 3)]
    calm = pd.Series(1.0 / len(assets), index=assets)
    stress = pd.Series((1.0 - float(p["stress_tilt"])) / len(assets), index=assets)
    stress.iloc[defensive] += float(p["stress_tilt"]) / len(defensive)
    res = rg.dynamic_risk_budget(inp.cov, q, {"calm": calm, "stress": stress}, vol_targets={"calm": float(p["target_vol_calm"]) * np.sqrt(inp.horizon / 252.0), "stress": float(p["target_vol_stress"]) * np.sqrt(inp.horizon / 252.0)},
                                 vol_floor_cap=float(p["gross_cap"]))
    w = res["weights"]
    rc = np.asarray(an.risk_decomposition(res["unit_weights"].to_numpy(), inp.cov.to_numpy())["share"])
    blocks = [bars("Risk budget (probability-blended)", assets, res["budget"].to_numpy(), "calm = equal; stress tilts by the stress_tilt share toward the lowest-volatility third of the assets (a stated rule)"),
              bars("Weights after scaling to the volatility target", assets, w.to_numpy()),
              kv("Regime and scaling", {"P(next regime = state 1)": float(q[0]), "P(next regime = state 2)": float(q[1]), "volatility of state 1 (daily)": float(flt["state_vol"][0]), "volatility of state 2 (daily)": float(flt["state_vol"][1]),
                                        "scale applied": res["scale"], "volatility before scaling": res["volatility_before_scaling"], "volatility after": res["volatility_after"], "target": res["target"], "cash": res["cash"],
                                        "max |risk share - budget| before scaling": float(np.abs(rc - res["budget"].to_numpy()).max())}, "the risk shares of the unscaled book equal the budget (exact risk budgeting)")]
    return Result(blocks, ctx.source, ctx.description, f"P(stress) next period {float(q[1]):.2f}; scale {res['scale']:.2f} to a volatility target of {res['target']:.4f} per horizon.", [],
                  ["regime probabilities are filtered from a Gaussian hidden Markov model on the equal-weighted market series of the window only", "the volatility targets and the stress tilt are choices, not estimates"])


def est_risk_budget(p):
    # the hidden-Markov fit inside it dominates and grows faster than linearly with the window (measured, one thread: 1.0 s at 300 days, 3.0 at 750, 8.1 at 1500, 21 at 2000, 29 at 3000); this is the upper envelope
    return 1.0 + 0.012 * int(p["n_obs"]) + estimated_seconds_inputs(int(p.get("n_assets", 10)), int(p["n_obs"]), p["cov_method"]) * 2


def run_drawdown_control(app, p):
    ctx = load(app, p)
    r = ctx.returns.mean(axis=1).to_numpy() * float(p["leverage"])
    sim = rg.simulate_drawdown_control(r, float(p["max_drawdown"]), float(p["power"]), float(p["floor"]))
    eq_u, eq_c = np.cumprod(1 + r), np.cumprod(1 + sim["controlled_returns"])
    blocks = [line("Equity: uncontrolled and drawdown-controlled", list(range(len(r))), {"uncontrolled": eq_u, "controlled": eq_c}, "day"),
              kv("Drawdown control", {"max drawdown, uncontrolled": sim["max_drawdown_uncontrolled"], "max drawdown, controlled": sim["max_drawdown_controlled"], "mean exposure scale": sim["mean_scale"],
                                      "total return, uncontrolled": sim["total_return_uncontrolled"], "total return, controlled": sim["total_return_controlled"]}, "the exposure on day t uses the drawdown through t-1; a gap move larger than the remaining room still breaches the limit")]
    if sim["max_drawdown_controlled"] > float(p["max_drawdown"]):
        blocks.append(text(f"The controlled path's maximum drawdown {sim['max_drawdown_controlled']:.3f} exceeds the limit {p['max_drawdown']:g}: a one-day move larger than the remaining room cannot be avoided by an exposure rule that reacts after the fact.", "warn"))
    return Result(blocks, ctx.source, ctx.description, f"Max drawdown {sim['max_drawdown_uncontrolled']:.3f} -> {sim['max_drawdown_controlled']:.3f}; mean exposure {sim['mean_scale']:.2f}.", [],
                  ["the rule scales an equal-weighted book of the universe; it is a risk rule, not an optimum, and its cost is the return given up (shown)"])


def est_drawdown(p):
    return 0.3 + int(p["n_obs"]) * 2e-5


# ===================================================================================================================== analytics
def _book_for(mid: str, inp, cons, p) -> dict:
    return M.run(mid, inp, cons, risk_aversion=float(p["risk_aversion"]), linear_cost=float(p["cost_bps"]) * 1e-4) if mid != "equal_weight" else M.run("equal_weight", inp, cons)


def run_contributions(app, p):
    ctx = load(app, p)
    inp = make_inputs(ctx, p)
    cons = make_constraints(ctx, inp, p)
    res = _book_for(p["book"], inp, cons, p)
    if res["weights"] is None:
        return Result([text(f"No book: {res['status']}. {res.get('reason', '')}", "warn")], ctx.source, ctx.description, res["status"], [res.get("reason", "")], [])
    w = res["weights"]
    tbl = an.marginal_contributions(w, inp.mu, inp.cov, risk_aversion=float(p["risk_aversion"]), linear_cost_slope=None)
    rd = an.risk_decomposition(w.to_numpy(), inp.cov.to_numpy())
    S = ev_scen = dist.historical_scenarios(inp.returns, inp.horizon)[-2500:]
    cd = an.cvar_decomposition(w.to_numpy(), S, float(p["alpha"]))
    cvt = pd.DataFrame({"weight": w, "marginal CVaR": cd["mcvar"], "CVaR contribution": cd["contribution"], "CVaR share": cd["share"]})
    blocks = [df_table("Marginal contributions to risk and return", tbl, "asset", "MCR = d volatility / d weight; MCRet = d expected return / d weight (= the forecast); marginal utility = mu - lambda Sigma w (what an optimiser equalises across the names it holds); "
                       "marginal Sharpe = d Sharpe / d weight"),
              bars("Share of portfolio volatility", list(w.index), rd["share"]),
              kv("Euler identities (contributions must add up)", {"sum of risk contributions": float(rd["ctr"].sum()), "portfolio volatility": rd["volatility"], "Euler gap (volatility)": rd["euler_gap"], "CVaR": cd["cvar"], "Euler gap (CVaR)": cd["euler_gap"]}),
              df_table(f"Marginal CVaR at {float(p['alpha']):.1%} (historical scenarios)", cvt, "asset")]
    return Result(blocks, ctx.source, ctx.description, f"Book: {LABEL.get(p['book'], p['book'])}. Largest risk share: {w.index[int(np.argmax(rd['share']))]} ({rd['share'].max():.1%}).", [], list(inp.notes))


def est_contrib(p):
    return _cost_seconds("mean_variance", p) + 0.3


def run_sensitivity(app, p):
    ctx = load(app, p)
    inp = make_inputs(ctx, p)
    cons = make_constraints(ctx, inp, p)
    obj = core.Objective(cov=inp.cov, mu=inp.mu, risk_aversion=float(p["risk_aversion"]), w0=inp.w0, linear_cost=float(p["cost_bps"]) * 1e-4)
    sol = an.solve_with_derivatives(obj, cons)
    if sol.status != "optimal":
        return Result([text(f"No book: {sol.status}. {sol.reason}", "warn")], ctx.source, ctx.description, sol.status, [sol.reason], [])
    J = an.weight_jacobian(sol, "mu")
    scale = float(p["shock_bp"]) * 1e-4
    jf = pd.DataFrame(J["dw_dmu"] * scale, index=inp.assets, columns=inp.assets)
    jl = an.weight_jacobian(sol, "risk_aversion")
    grid = an.grid_sensitivity(obj, cons, {"mu_scale": [0.5, 1.0, 1.5], "cov_scale": [0.8, 1.0, 1.25], "cost_scale": [0.0, 1.0, 4.0]}) if p["grid"] else None
    boot = None
    if int(p["n_boot"]) > 0:
        def alloc(win):
            i2 = M.estimate_inputs(win, inp.horizon, p["cov_method"], p["mu_method"], w0=inp.w0)
            r = M.run("mean_variance", i2, cons, risk_aversion=float(p["risk_aversion"]), linear_cost=float(p["cost_bps"]) * 1e-4)
            if r["weights"] is None:
                raise RuntimeError(r["status"])
            return r["weights"]
        boot = an.bootstrap_dispersion(inp.returns, alloc, int(p["n_boot"]), 10.0, int(p["seed"]))
    blocks = [df_table(f"Exact change of the optimal weights (rows) for a +{p['shock_bp']:g} bp change of each asset's expected return (columns)", jf, "weight of", "implicit-function derivative of the QP at the active set (checked against finite differences and, for a free set, a closed form); one-sided where a constraint is weakly active"),
              table("Change of the optimal weights for +1 of risk aversion", ["asset", "dw / d lambda"], [[a, float(v)] for a, v in zip(inp.assets, jl["dw_dlambda"])]),
              kv("Active set at the solution", {"active rows": ", ".join(J["active_rows"][:12]) + (" ..." if len(J["active_rows"]) > 12 else ""), "weakly active rows": ", ".join(J["weakly_active"][:8])})]
    if grid:
        s = grid["summary"] or {}
        blocks.append(kv("Grid of scalings (mu 0.5-1.5, covariance 0.8-1.25, costs 0-4): how far the book moves", {**{k: v for k, v in s.items()}, "points": len(grid["points"]), "failed": grid["failed"]}, "the whole grid is reported; no point is chosen"))
    if boot:
        blocks.append(df_table(f"Bootstrap dispersion of the weights ({boot['n_boot']} stationary-bootstrap resamples)", pd.DataFrame({"point": boot["point"], "mean": boot["mean"], "sd": boot["sd"], "p05": boot["p05"], "p95": boot["p95"]}), "asset",
                               f"mean L1 distance to the point book: {boot['mean_l1_distance_to_point']:.3f}; failed resamples: {boot['failed']}"))
    return Result(blocks, ctx.source, ctx.description, "The weights respond to the expected returns as shown; the bootstrap dispersion is what an estimate of the inputs does to the book.", [], list(inp.notes))


def est_sensitivity(p):
    return _cost_seconds("mean_variance", p) + 0.5 + int(p["n_boot"]) * 0.02 * (int(p.get("n_assets", 10)) / 10.0) + (27 * 0.03 if p["grid"] else 0)


def run_stress(app, p):
    ctx = load(app, p)
    inp = make_inputs(ctx, p)
    cons = make_constraints(ctx, inp, p)
    res = _book_for(p["book"], inp, cons, p)
    if res["weights"] is None:
        return Result([text(f"No book: {res['status']}. {res.get('reason', '')}", "warn")], ctx.source, ctx.description, res["status"], [res.get("reason", "")], [])
    w = res["weights"].to_numpy()
    rows = []
    for vs in (1.0, 1.5, 2.0):
        for cs in (0.0, 0.5, 1.0):
            s = an.stress_volatility(w, inp.cov.to_numpy(), vs, cs)
            rows.append([vs, cs, s["stressed_volatility"], s["ratio"]])
    return Result([table("Volatility of the book under a volatility scale and a correlation shock rho -> rho + s (1 - rho)", ["volatility x", "correlation shock s", "volatility per horizon", "ratio to base"], rows,
                         "s = 1 is perfect correlation: diversification disappears and the book's volatility is the weighted sum of the assets' volatilities")], ctx.source, ctx.description,
                  f"Base volatility {rows[0][2]:.4%}; under 2x volatility and perfect correlation {rows[-1][2]:.4%}.", [], [])


def est_stress(p):
    return _cost_seconds("mean_variance", p)


# ===================================================================================================================== alpha
def _alpha_sim(p, n_assets: int, T: int):
    """Simulated world with a known predictable component: the next return = beta * s + noise; K sources observe s with independent (or correlated) errors."""
    rng = np.random.default_rng(int(p["seed"]))
    n, K = n_assets, int(p["n_sources"])
    names = [f"S{i + 1}" for i in range(n)]
    idx = pd.bdate_range("2012-01-01", periods=T)
    sig = rng.standard_normal((T, n)) * float(p["signal_sd"])
    noise = rng.standard_normal((T, n)) * float(p["noise_sd"])
    ret = pd.DataFrame(sig + noise, index=idx, columns=names)                                   # return at t+1 is sig[t] + noise; we shift below so that the forecast at t predicts the return over (t, t+1]
    realised = ret.copy()
    f = {}
    common = rng.standard_normal((T, n))
    sds = np.linspace(1.0, float(p["quality_ratio"]), K) * float(p["source_noise"])
    for k in range(K):
        e = np.sqrt(1 - float(p["error_corr"])) * rng.standard_normal((T, n)) + np.sqrt(float(p["error_corr"])) * common
        f[f"source_{k + 1}"] = pd.DataFrame(sig + sds[k] * e, index=idx, columns=names)
    # forecasts made at date t are for the NEXT period: shift the realised returns back so that realised.loc[t] = return over (t, t+1]
    returns = realised.shift(1).fillna(0.0)
    return f, returns, sds, names


def run_alpha(app, p):
    n = int(p["n_assets"])
    T = int(p["n_obs"])
    if p["source"] == "simulated":
        f, R, sds, names = _alpha_sim(p, n, T)
        h = 1
        out = al.walk_forward_combine(f, R, h, p["method"], min_history=int(p["min_history"]), refit_every=21, shrink=float(p["shrink"]), lam=float(p["lam"]))
        comb = out["combined"]
        real = al.forward_returns(R, h)
        msg = []
        S_all, nerr = al.error_covariance(f, real.dropna(how="all"), 0.0)
        w_star = al.blue_weights(S_all)
        sd_true = sds
        w_true = (1 / sd_true ** 2) / (1 / sd_true ** 2).sum() if float(p["error_corr"]) == 0 else None
        rows = []
        lo = comb.dropna(how="all").index[0]
        for k in list(f) + ["combined"]:
            fk = comb if k == "combined" else f[k]
            e = (real - fk).loc[lo:].stack().dropna()
            y = real.loc[lo:].stack().dropna()
            fv = fk.loc[lo:].stack().reindex(y.index).dropna()
            rows.append([k, float((e ** 2).mean()), float(np.corrcoef(fv.to_numpy(), y.reindex(fv.index).to_numpy())[0, 1])])
        blocks = [table("Out-of-sample forecast error (mean squared error) and correlation with the realised return", ["forecast", "MSE", "correlation with realised"], rows, "from the first date the combination existed; weights use only errors that were known then"),
                  table("Combination weights (last refit)", ["source", "weight (walk-forward)", "weight (all-sample BLUE, hindsight)", "weight (true error variances, known to the simulation)"],
                        [[k, float(out["weights"].iloc[-1][k]), float(w), None if w_true is None else float(wt)] for k, w, wt in zip(f, w_star, w_true if w_true is not None else w_star)]),
                  kv("Error variance of the combination", {"BLUE variance 1/(1'S^-1 1) (in-sample estimate)": float(1.0 / (np.ones(len(f)) @ np.linalg.solve(S_all, np.ones(len(f))))), "best single source": float(S_all.diagonal().min()),
                                                           "pooled errors": int(nerr)})]
        desc = f"SIMULATED: {n} assets, {T} days, {len(f)} sources observing a common predictable component with independent{'ly' if float(p['error_corr']) == 0 else ' (correlation ' + str(p['error_corr']) + ')'} errors of different quality; the truth is known."
        return Result(blocks, "simulated", desc, f"Combination MSE {rows[-1][1]:.5g} against the best single source {min(r[1] for r in rows[:-1]):.5g}.", [], ["a combination cannot beat the best source when the other sources add no independent information; errors are estimated from the history that was known at each date"])
    from ..alphalab.discover import signal_library
    from .alpha_ml_common import platform_prices
    px, info = platform_prices(app, min_assets=5, min_days=500)
    lib = signal_library(px)
    names_sig = ["mom_126", "rev_21", "lowvol_63"][: int(p["n_sources"])]
    R = px.pct_change().fillna(0.0)
    h = int(p["horizon"])
    real = al.forward_returns(R, h)
    f = {}
    for s in names_sig:                                                                    # calibrated forecast: z-score x expanding pooled slope, using only outcomes known at each date
        z = lib[s].sub(lib[s].mean(axis=1), axis=0).div(lib[s].std(axis=1), axis=0)
        csxy = (z * real).sum(axis=1).fillna(0.0).cumsum()
        csxx = (z * z).where(real.notna()).sum(axis=1).fillna(0.0).cumsum()
        slope = (csxy.shift(h) / csxx.shift(h)).where(np.arange(len(px)) >= 250 + h)          # pairs of dates u <= t - h only: their outcomes are known at t
        f[s] = z.mul(slope, axis=0)
    out = al.walk_forward_combine({k: v.fillna(0.0) for k, v in f.items()}, R, h, p["method"], min_history=int(p["min_history"]) + 250, refit_every=21, shrink=float(p["shrink"]), lam=float(p["lam"]))
    comb = out["combined"]
    lo = comb.dropna(how="all").index[0]
    rows = []
    for k in list(f) + ["combined"]:
        fk = comb if k == "combined" else f[k].fillna(0.0)
        e = (real - fk).loc[lo:].stack().dropna()
        y = real.loc[lo:].stack().dropna()
        fv = fk.loc[lo:].stack().reindex(y.index).dropna()
        rows.append([k, float((e ** 2).mean()), float(np.corrcoef(fv.to_numpy(), y.reindex(fv.index).to_numpy())[0, 1])])
    base_mse = float(((real.loc[lo:]) ** 2).stack().mean())
    blocks = [table("Out-of-sample forecast error and correlation with the realised return (HISTORICAL)", ["forecast", "MSE", "correlation with realised", "MSE relative to forecasting zero"], [r + [r[1] / base_mse] for r in rows],
                    "a relative MSE at or above 1 means the forecast is no better than predicting zero; overlapping horizons make the sampling error of these figures larger than their count suggests"),
              df_table("Combination weights by refit date (last 10)", out["weights"].tail(10), "date")]
    return Result(blocks, "platform", f"HISTORICAL: bundled ETFs {info['first']} to {info['last']} (train and validation segments only); price-based example signals calibrated by an expanding pooled regression using only outcomes known at each date.",
                  f"Combined forecast MSE {rows[-1][1] / base_mse:.4f} of the zero-forecast MSE.", [], ["example signals from the platform's signal library, not recommendations; no claim of alpha: the point of the table is the size of the error"])


def est_alpha(p):
    return 1.0 + (int(p["n_obs"]) * int(p["n_assets"]) * 3e-5 if p["source"] == "simulated" else 12.0)


# ===================================================================================================================== validate
def _spec_for(m: str, p: dict) -> tuple:
    prm = {"risk_aversion": float(p["risk_aversion"]), "linear_cost": float(p["cost_bps"]) * 1e-4}
    if m == "distributional_density":                                                   # the density-forecast scenarios of src/distributional, refitted at every decision on the window before it
        return "distributional", {**prm, "scenarios": "density_forecast", "density_model": "vol_scaled_normal", "n_scenarios": 1500, "utility": "crra", "param": float(p["risk_aversion"])}
    if m == "distributional_t":
        return "distributional", {**prm, "scenarios": "student_t_copula", "n_scenarios": 1500, "utility": "crra", "param": float(p["risk_aversion"])}
    if m in ("cvar", "dro_cvar"):
        prm.update(max_scenarios=500)
    if m in ("cdar", "maxdd"):
        prm.update(max_scenarios=300)
    if m == "bayesian":
        prm.update(n_draws=20)
    if m == "robust":
        prm.update(box_z=1.0)
    if m == "uncertainty_aware":
        prm.update(z=1.0)
    if m == "distributional":
        prm.update(n_scenarios=1500)
    return m, prm


WF_METHODS = ["equal_weight", "inverse_vol", "min_variance", "mean_variance", "risk_parity", "hrp", "herc", "nco", "robust", "uncertainty_aware", "cvar", "bayesian", "black_litterman", "distributional_t", "distributional_density"]


def run_walk_forward(app, p):
    ctx = load(app, p)
    names = [m.strip() for m in p["methods"].split(",") if m.strip()]
    bad = [m for m in names if m not in WF_METHODS]
    if bad or not 2 <= len(names) <= 8 or len(set(names)) != len(names):
        raise ApiError(f"methods: 2 to 8 distinct names from {WF_METHODS}")
    if "equal_weight" not in names:
        names = ["equal_weight"] + names
    cons = make_constraints(ctx, M.Inputs(ctx.returns, pd.Series(0.0, index=ctx.returns.columns), pd.DataFrame(), 1), p)
    specs = {m: _spec_for(m, p) for m in names}
    try:
        r = ev.walk_forward(ctx.returns, specs, cons, window=int(p["window"]), step=int(p["step"]), cov_method=p["cov_method"], mu_method=p["mu_method"], cost_bps=float(p["cost_bps"]), max_dates=int(p["max_dates"]),
                            seed=int(p["seed"]), n_boot=200)
    except ValueError as error:
        raise ApiError(str(error)) from None
    t = pd.DataFrame(r["table"]).T
    cmp_rows = [[k, v["sharpe_diff"], v["sharpe_diff_ci"][0], v["sharpe_diff_ci"][1], v["mean_diff_daily"], v["p_hac"], v["p_hac_holm"], v["p_bootstrap"], v["p_bootstrap_holm"], "yes" if v["outperforms"] else ("worse" if v["underperforms"] else "no")]
                for k, v in r["comparisons"].items()]
    eq = (1 + r["net_returns"]).cumprod()
    blocks = [df_table("Out-of-sample net performance (annualised; costs included)", t[["ann_return", "ann_vol", "sharpe", "max_drawdown", "mean_turnover", "total_cost_bps", "failed_decisions", "uncertified_solves", "max_constraint_violation"]], "method"),
              line("Net equity", list(range(len(eq))), {k: eq[k].to_numpy() for k in eq.columns}, "day"),
              table("Comparison with 1/N (paired, same days)", ["method", "Sharpe difference", "bootstrap 2.5%", "bootstrap 97.5%", "mean daily difference", "p mean diff (HAC)", "p mean diff (HAC, Holm)", "p Sharpe diff (bootstrap)", "p Sharpe diff (bootstrap, Holm)", "outperforms 1/N"], cmp_rows, r["multiple_testing"])]
    n_out = sum(1 for v in r["comparisons"].values() if v["outperforms"])
    reading_ = f"{n_out} of {len(cmp_rows)} methods outperform 1/N after Holm adjustment." if cmp_rows else ""
    return Result(blocks, ctx.source, ctx.description, reading_, ["Out-of-sample here means walk-forward on development data: each decision uses only the window before it, but the choice of methods and settings is a look at this sample."]
                  + (["failed decisions held the previous book: see the failed_decisions column"] if any(v["failed_decisions"] for v in r["table"].values()) else []),
                  [f"{r['n_decisions']} decisions, window {r['window']}, step {r['step']}, cost {r['cost_bps']:g} bp per unit traded; {r['seconds']:.1f} s", "optimised portfolios rarely beat 1/N on small universes with an estimated mean: read the intervals, not the ranking"])


def est_walk_forward(p):
    names = [m for m in p["methods"].split(",") if m.strip()]
    n = int(p.get("n_assets", 10)) if p["source"] == "simulated" else 8
    per = 0.02 + 0.002 * n + (0.05 * (n / 10.0) ** 2)
    per += 0.4 * (n / 10.0) ** 2 * sum(1 for m in names if m.strip().startswith("distributional")) / max(len(names), 1)
    dec = min(int(p["max_dates"]), max(0, (int(p["n_obs"]) - int(p["window"])) // int(p["step"])))
    return 1.0 + (len(names) + 1) * dec * per * 3.0


def run_audit(app, p):
    ctx = load(app, p)
    inp = make_inputs(ctx, p)
    base = make_constraints(ctx, inp, p)
    from dataclasses import replace
    packs = {"as requested": base, "tight caps (max weight 1.5/N)": replace(base, max_weight=1.5 / len(inp.assets), min_weight=0.0, net_exposure=1.0), "impossible: max weight 1/(2N) with net 1": replace(base, max_weight=0.5 / len(inp.assets), net_exposure=1.0),
             "long-short 130/30": replace(base, min_weight=-0.15, max_weight=0.3, gross_leverage=1.6, net_exposure=1.0)}
    methods = ["mean_variance", "min_variance", "robust", "cvar", "risk_parity", "hrp"]
    rows = []
    for label, c in packs.items():
        for r in ev.feasibility_audit(ctx.returns, methods, [c], window=min(252, len(ctx.returns)), horizon=int(p["horizon"]), cov_method=p["cov_method"]):
            rows.append([label, r["method"], r["status"], r.get("feasible_book"), r.get("max_violation"), r.get("kkt_ok"), (r.get("reason") or "")[:90]])
    stab = []
    for m in ("mean_variance", "min_variance", "robust", "risk_parity", "hrp"):
        s = ev.numerical_stability(inp, base, m, {"risk_aversion": float(p["risk_aversion"])} if m in ("mean_variance", "robust") else {})
        stab.append([m, s.get("max_weight_change"), s.get("lipschitz_ratio"), s.get("scale_invariance_residual")])
    cond = ev.condition_report(inp.cov)
    blocks = [table("Feasibility and constraint satisfaction: every method under four constraint sets", ["constraint set", "method", "status", "returned book within limits", "largest violation", "KKT certified", "reason"], rows,
                    "an infeasible set returns no book and a diagnosis; a heuristic book (hierarchical, risk parity) can breach limits it does not know about: it is reported"),
              table("Numerical stability (relative perturbation 1e-8 of the inputs; mean and covariance scaled by 7)", ["method", "max weight change", "change / perturbation", "scale-invariance residual"], stab,
                    "the scale-invariance residual should be ~0 for the mean-variance family (weights depend on mu and Sigma only through their ratio)"),
              kv("Covariance conditioning", cond)]
    return Result(blocks, ctx.source, ctx.description, "Infeasible constraint sets are refused with a diagnosis; feasible ones return certified books.", [], list(inp.notes))


def est_audit(p):
    return 6.0 + _cost_seconds("mean_variance", p) * 8


def run_assets(app, p):
    import pandas as pd_
    from ..instruments.base import Instrument
    from ..instruments.crypto import crypto_perp
    from ..instruments.fx import fx_spot
    from ..instruments.futures import Future
    from ..instruments.options import make_option
    exp = pd_.Timestamp("2027-06-18")
    S = float(p["spot"])
    instruments = {"SPY (equity)": Instrument(instrument_id="SPY", asset_class="equity", instrument_type="equity", lot_size=1.0, margin_type="none"),
                   "ES (future, x50)": Future(instrument_id="ESM7", asset_class="future", instrument_type="future", contract_multiplier=50.0, tick_size=0.25, margin_type="percent", initial_margin=0.06, expiry=exp, root="ES"),
                   "EURUSD (fx spot)": fx_spot("EUR", "USD", lot_size=1000.0), "BTC (linear perpetual)": crypto_perp("BINANCE", "BTC", "USDT", contract_multiplier=0.001, tick_size=0.1, margin_type="percent", initial_margin=0.1, lot_size=1.0)}
    prices = {"SPY (equity)": S, "ES (future, x50)": S * 10.0, "EURUSD (fx spot)": 1.08, "BTC (linear perpetual)": 60000.0}
    opt = make_option("SPY", exp, "call", S, 100.0)
    greeks = opt.greeks(S, float(p["vol"]), pd_.Timestamp("2026-12-07"))
    instruments["SPY call (delta-equivalent)"] = opt
    prices["SPY call (delta-equivalent)"] = S
    deltas = {"SPY call (delta-equivalent)": greeks["delta"]}
    tab = ins.exposure_table({k: v for k, v in instruments.items() if k != "SPY call (delta-equivalent)"}, prices)
    w = pd_.Series({k: float(p["weight"]) for k in tab.index})
    contracts = ins.contracts_for_weights(w, float(p["capital"]), {k: instruments[k] for k in tab.index}, prices)
    opt_row = {"exposure per contract (delta x multiplier x S)": ins.exposure_per_unit(opt, S, delta=greeks["delta"]), "delta": greeks["delta"], "gamma": greeks["gamma"], "vega": greeks["vega"],
               "second-order error of delta-equivalence for a 5% move (per contract)": ins.option_second_order_error(greeks["gamma"], 0.05 * S, 1.0, 100.0)}
    blocks = [table("Exposure and margin per unit", ["instrument", "asset class", "type", "exposure per unit", "margin rate", "unmodelled risks"], [[k, r["asset_class"], r["type"], r["exposure_per_unit"], r["margin_rate"], r["unmodelled"]] for k, r in tab.iterrows()]),
              table(f"Contracts for a weight of {p['weight']:g} of a {p['capital']:.0f} book (whole lots, rounded toward zero)", ["instrument", "target weight", "contracts", "held weight", "weight error"],
                    [[k, r["target_weight"], r["contracts"], r["held_weight"], r["weight_error"]] for k, r in contracts.iterrows()]),
              kv("Option as a delta-equivalent exposure", opt_row, "gamma, vega and theta are NOT in the covariance risk of the allocator; the second-order error shows what the delta-equivalent misses"),
              table("Asset-class support", ["asset class", "status", "exposure", "data on the platform", "not modelled"], [[r["asset_class"], r["status"], r["exposure"], r["data_on_platform"], "; ".join(r["unmodelled"])] for r in ins.support_matrix()])]
    return Result(blocks, "user_file", "Instruments built from src/instruments with the prices you typed (illustrative: not market data).", "Linear instruments map to exact exposures; options are first order; swaps need a supplied PV01 and rate covariance.", [],
                  ["no bundled series exists for FX, futures, options or swaps: the engine accepts their return or risk-factor series when supplied"])


def est_assets(p):
    return 0.5


def _tab(*specs):
    return list(specs)


def precheck(app, kid: str, p: dict) -> None:
    """Everything that can be refused without solving: the data (tickers, your table), the text fields, the weight bounds, the method list. Runs before a job is submitted."""
    if "n_factors" in p:                                                                  # the kinds that take the common data fields
        ctx = load(app, p)
        if "min_weight" in p and "max_weight" in p and p["min_weight"] > p["max_weight"]:
            raise ApiError("the minimum weight exceeds the maximum weight")
        assets = list(ctx.returns.columns)
        if kid == "black_litterman":
            parse_views(p["views_text"], assets)
        if kid == "risk_parity":
            parse_budget(p["budget_text"], assets)
        if kid == "walk_forward":
            names = [m.strip() for m in p["methods"].split(",") if m.strip()]
            if [m for m in names if m not in WF_METHODS] or not 2 <= len(names) <= 8 or len(set(names)) != len(names):
                raise ApiError(f"methods: 2 to 8 distinct names from {WF_METHODS}")
            if len(ctx.returns.dropna(how="any")) < int(p["window"]) + 3 * int(p["step"]):
                raise ApiError(f"{len(ctx.returns)} rows with a window of {p['window']} and a step of {p['step']} give fewer than 3 decision dates")
        if kid == "capacity" and p["aum_min"] >= p["aum_max"]:
            raise ApiError("aum_min must be below aum_max: the capacity grid runs from the smallest to the largest AUM")
        if kid in ("capacity",) or (kid == "constrained" and p.get("use_liquidity")):
            if ctx.adv is None:
                raise ApiError("liquidity and capacity need average daily volume: use the platform source or the simulated world")
        if kid == "constrained" and p.get("use_factors"):
            parse_factor_bands(p["factor_bands"])
            if ctx.source != "platform":
                raise ApiError("Fama-French loadings need dates that match the factor file: use the platform source (the market-beta band works on every source)")
            from ..portfolio.engine.factors import FACTOR_DIR

            if not FACTOR_DIR.exists():
                raise ApiError("the cached Fama-French factor files are not in this checkout (data/raw/factors)")
        if kid == "constrained" and p.get("use_systemic"):
            parse_asset_caps(p["systemic_caps_text"], assets)
        if kid == "regime" and p.get("regime_path_text", "").strip():
            external_regime_path(ctx, p, int(p["n_states"]))
        if kid == "constrained" and p.get("use_groups") and not ctx.groups:
            raise ApiError("group caps need asset classes: use the platform source")


def KINDS():
    from dataclasses import replace as _r
    LONG = [_r(f, default=1500) if f.key == "n_obs" else f for f in DATA]
    base_cons = DATA + ESTIMATION + CONSTRAINTS
    dyn_data = [Fld("n_assets", "Assets", "int", 5, 2, 12), Fld("periods", "Periods in the plan", "int", 8, 2, 30), Fld("horizon", "Days per period (scale of the covariance)", "int", 21, 1, 63),
                Fld("alpha0", "Initial expected return scale per period", "number", 0.004, 0.0, 0.05), Fld("phi", "Persistence of the expected return per period", "number", 0.8, 0.0, 1.0), Fld("risk_aversion", "Risk aversion", "number", 5.0, 0.1, 100.0),
                Fld("cost_bps", "Linear cost (bp per unit traded)", "number", 5.0, 0.0, 200.0), Fld("quad_cost", "Quadratic (impact) cost k", "number", 0.002, 0.0, 1.0), Fld("min_weight", "Minimum weight", "number", 0.0, -1.0, 1.0),
                Fld("max_weight", "Maximum weight", "number", 0.5, 0.01, 1.0), Fld("gross_max", "Gross limit", "number", 1.0, 0.1, 5.0), Fld("use_turnover", "Cap the turnover per period", "check", False),
                Fld("max_turnover", "Turnover cap", "number", 0.5, 0.0, 4.0, show=("use_turnover", [True])), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)]
    return {
        "construct": _construct_kinds(),
        "constraints": [
            Kind("constrained", "Constrained allocation (all limits)", ("S18.0.15", "S18.0.16", "S18.0.17", "S18.0.18", "S18.0.19", "S18.0.20"), base_cons + CONSTRAINT_PACK, run_constrained, est_constrained,
                 "mean-variance with transaction costs, a turnover cap, liquidity, borrow, leverage, margin, a market-beta band and group caps; infeasible sets are diagnosed; shadow prices show which limit costs what"),
            Kind("capacity", "Capacity-aware allocation (AUM curve)", ("S18.0.21",), base_cons + [Fld("max_participation", "Largest trade as a share of one day's volume", "number", 0.1, 0.0001, 1.0),
                                                                                                     Fld("impact_y", "Impact coefficient Y (square-root law)", "number", 0.5, 0.0, 5.0), Fld("aum_min", "Smallest AUM", "number", 1e6, 1e4, 1e12),
                                                                                                     Fld("aum_max", "Largest AUM", "number", 1e10, 1e5, 1e13), Fld("n_points", "AUM points", "int", 8, 3, 14)], run_capacity, est_capacity,
                 "re-solves the cost-aware allocation (square-root impact, participation limit) at each AUM and reports the net return, the profit and where it peaks"),
        ],
        "dynamic": [
            Kind("multiperiod", "Multi-period plan versus myopic", ("S18.0.14",), dyn_data, run_multiperiod, est_multiperiod, "a joint plan over a decaying expected-return path with trading costs, solved as one quadratic programme and certified"),
            Kind("risk_budget", "Dynamic risk budgets", ("S18.0.22",), DATA + ESTIMATION + [Fld("stress_tilt", "Stress tilt toward the lowest-volatility third", "number", 0.6, 0.0, 1.0), Fld("target_vol_calm", "Annual volatility target, calm", "number", 0.12, 0.01, 0.6),
                                                                                         Fld("target_vol_stress", "Annual volatility target, stress", "number", 0.06, 0.01, 0.6), Fld("gross_cap", "Largest scaling of the unit book", "number", 2.0, 0.1, 5.0)], run_risk_budget,
                 est_risk_budget, "risk budgets and a volatility target blended with the filtered regime probabilities; exact risk budgeting"),
            Kind("drawdown_control", "Drawdown-aware exposure", ("S18.0.10",), DATA + [Fld("leverage", "Leverage of the equal-weighted book", "number", 1.0, 0.1, 5.0), Fld("max_drawdown", "Drawdown limit", "number", 0.15, 0.01, 0.9),
                                                                                       Fld("power", "Exponent of the scaling rule", "number", 1.0, 0.1, 5.0), Fld("floor", "Exposure floor", "number", 0.0, 0.0, 1.0)], run_drawdown_control, est_drawdown,
                 "scales exposure by (1 - drawdown / limit)^power day by day (a rule; the gap risk it cannot avoid is shown)"),
        ],
        "analytics": [
            Kind("contributions", "Marginal contributions to risk and return", ("S18.0.25", "S18.0.26"), base_cons + [Fld("book", "Book", "select", "mean_variance", options=["mean_variance", "min_variance", "risk_parity", "hrp", "equal_weight"]),
                                                                                                                   Fld("alpha", "CVaR level", "number", 0.95, 0.5, 0.995)], run_contributions, est_contrib,
                 "MCR and risk contributions (volatility and CVaR), MCRet and the marginal utility the optimiser equalises, marginal Sharpe; Euler identities checked"),
            Kind("sensitivity", "Portfolio sensitivity analysis", ("S18.0.27",), base_cons + [Fld("shock_bp", "Shock to each expected return (bp per horizon)", "number", 10.0, 0.1, 500.0), Fld("grid", "Re-solve on a grid of scalings", "check", True),
                                                                                              Fld("n_boot", "Bootstrap resamples (0: none)", "int", 20, 0, 60)], run_sensitivity, est_sensitivity,
                 "exact derivative of the optimal weights with respect to the inputs, a grid of scalings, bootstrap dispersion of the book"),
            Kind("stress", "Volatility and correlation stress", ("S18.0.27",), base_cons + [Fld("book", "Book", "select", "mean_variance", options=["mean_variance", "min_variance", "risk_parity", "hrp", "equal_weight"])], run_stress, est_stress,
                 "the book's volatility under scaled volatilities and correlations moved toward one"),
        ],
        "alpha": [
            Kind("combine", "Combination of return forecasts", ("S18.0.24",), [Fld("source", "Data", "select", "simulated", options=["simulated", "platform"]), Fld("n_assets", "Assets (simulated)", "int", 20, 5, 40, show=("source", ["simulated"])),
                                                                                  Fld("n_obs", "Days (simulated)", "int", 1200, 400, 3000, show=("source", ["simulated"])), Fld("n_sources", "Forecast sources", "int", 3, 2, 3), Fld("horizon", "Horizon (days, platform)", "int", 5, 1, 21, show=("source", ["platform"])),
                                                                                  Fld("signal_sd", "Predictable component sd (simulated)", "number", 0.003, 0.0, 0.02, show=("source", ["simulated"])), Fld("noise_sd", "Unpredictable return sd (simulated)", "number", 0.01, 0.001, 0.05, show=("source", ["simulated"])),
                                                                                  Fld("source_noise", "Error sd of the best source (simulated)", "number", 0.004, 0.0005, 0.05, show=("source", ["simulated"])), Fld("quality_ratio", "Error sd of the worst source over the best", "number", 2.5, 1.0, 10.0, show=("source", ["simulated"])),
                                                                                  Fld("error_corr", "Correlation of the sources' errors (simulated)", "number", 0.0, 0.0, 0.95, show=("source", ["simulated"])), Fld("method", "Method", "select", "blue", options=list(al.METHODS)),
                                                                                  Fld("min_history", "Minimum history before combining (days)", "int", 120, 60, 500), Fld("shrink", "Shrink the error covariance toward its diagonal", "number", 0.2, 0.0, 1.0),
                                                                                  Fld("lam", "Shrink the weights toward equal", "number", 0.2, 0.0, 1.0), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_alpha, est_alpha,
                 "inverse-variance and best-linear-unbiased combination of forecasts, walk-forward with errors known at each date"),
        ],
        "validate": [
            Kind("walk_forward", "Out-of-sample comparison", ("S18.0.29",), LONG + ESTIMATION + CONSTRAINTS + [Fld("methods", "Methods (comma separated, from: " + ", ".join(WF_METHODS) + ")", "text", "min_variance, risk_parity, hrp, mean_variance, robust", hi=200),
                                                                                                              Fld("window", "Estimation window (days)", "int", 504, 120, 1500), Fld("step", "Rebalance every (days)", "int", 21, 5, 126), Fld("max_dates", "Most recent decision dates", "int", 40, 5, 120)],
                 run_walk_forward, est_walk_forward, "walk-forward net-of-cost comparison against 1/N with HAC and bootstrap intervals and Holm adjustment across the family"),
            Kind("audit", "Feasibility and numerical-stability audit", ("S18.0.29",), DATA + ESTIMATION + CONSTRAINTS, run_audit, est_audit, "every method under four constraint sets (one impossible), solver status and certificates, perturbation and scale-invariance checks"),
            Kind("assets", "Asset classes and instruments", ("S18.0.28",), [Fld("spot", "SPY price", "number", 450.0, 1.0, 10000.0), Fld("capital", "Capital", "number", 1e6, 1e4, 1e10), Fld("weight", "Weight of each instrument", "number", 0.1, -2.0, 2.0),
                                                                              Fld("vol", "Option volatility", "number", 0.2, 0.05, 1.5)], run_assets, est_assets,
                 "exposures, margin and lot rounding of equities, futures, FX, perpetuals and an option; what each asset class supports and what it does not"),
            Kind("rates", "Rates and swaps book (PV01, DV01 limits)", ("S18.0.28",), RATES_FIELDS, run_rates, lambda p: 1.0 + 0.4 * len(p["tenors_text"].split(",")),
                 "pay-fixed par swaps priced by src.swaps, PV01 by full repricing, a gross DV01 limit and a net DV01 band as constraints, expected return from carry and roll-down; the curve and the yield-change covariance are assumptions"),
        ],
    }
