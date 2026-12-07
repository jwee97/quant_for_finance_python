"""Liquidity contagion and systemic risk endpoints (MASTER_SPEC section 12): ``src/systemic`` plus the platform's own liquidation, cash-flow and margin components, checked against closed forms.

``GET  /api/systemic/catalog``    the S12 requirements with what was reused and what is new, the scenario parameter registry (hypothetical or calibrated), caps, references with verification status, limitations
``POST /api/systemic/measure``    CoVaR / DeltaCoVaR (quantile regression, empirical band / exceedance), rolling CoVaR, MES, long-run MES, SRISK
``POST /api/systemic/liquidity``  liquidity-adjusted VaR / ES (exogenous and endogenous) and the portfolio liquidation horizon (exact, with participation limits and an impact budget)
``POST /api/systemic/stress``     reverse stress testing (closed form, secular equation, numerical), correlation under stress (truncation null, copula tails, regime mixture)
``POST /api/systemic/firesale``   overlap networks, linear fire-sale amplification, the nonlinear equilibrium, margin spirals, endogenous impact, funding vs market liquidity, induced covariance
``POST /api/systemic/clearing``   Eisenberg-Noe / Rogers-Veraart clearing, uniqueness, the Glasserman-Young contagion check, Furfine cascades, DebtRank-style propagation
``POST /api/systemic/agents``     the multi-agent liquidation simulation with conservation identities
``POST /api/systemic/collateral`` collateral constraints, forced liquidation, cash-flow waterfall, redemption events
``POST /api/systemic/scenario``   the integration scenario: every parameter labelled calibrated or hypothetical; a hypothetical outcome is never a forecast

Sources: ``simulated`` (generated worlds and networks: ASSUMPTIONS), ``platform`` (the bundled daily prices, a historical illustration), ``user_file`` (numbers you type). No fundamentals, depth, funding or
balance-sheet data is held by the platform, nothing here reads a saved experiment or touches the protected NVDA/MU holdout or ML test/forward segments, and a simulated cascade is an illustration of a
mechanism, never a prediction.
"""

from __future__ import annotations

import math

import numpy as np

from ..assets import common
from ..systemic import agents as ag
from ..systemic import clearing as cl
from ..systemic import firesale as fs
from ..systemic import funding as fd
from ..systemic import liquidity as lq
from ..systemic import measures as ms
from ..systemic import scenario as sc
from ..systemic import stress as st
from .api import ApiError
from .payload import clean

SYNC_SECONDS, JOB_SECONDS = 6.0, 240.0
CAPS = {"n_obs": 5000, "n_boot": 200, "factors": 30, "positions": 60, "firms": 100, "agents": 2000, "assets": 20, "nodes": 300, "rounds": 500, "demand_days": 500}

ROWS = [
    ("S12.0.01", "Overlapping portfolio networks", "new", "firesale.overlap_matrices (min-overlap, cosine, co-holding, holder concentration) and the amplification matrix B and spillover matrix T built from the same weights"),
    ("S12.0.02", "Fire-sale externalities", "new", "firesale.fire_sale_linear (first round and fixed point, checked against iteration) and equilibrium_fire_sale (nonlinear, exact revaluation, greatest fixed point; closed form for the homogeneous case)"),
    ("S12.0.03", "Endogenous market impact", "new", "firesale.endogenous_impact_single / _sqrt / _system: closed forms with a tipping point; compared with Picard iteration"),
    ("S12.0.04", "Funding liquidity risk", "new", "funding.funding_vs_market (margin channel) and firesale margin_sensitivity (margins rising with the drop)"),
    ("S12.0.05", "Market liquidity risk", "reuse + new", "src/algo/liquidation.py cost model reused by liquidity.lvar_endogenous; depth in firesale; stressed ADV in liquidity.horizon_with_limits"),
    ("S12.0.06", "Margin spirals", "reuse + new", "firesale.margin_spiral (round-by-round path, closed form B < 1 stability, funding channel) on the verified margin arithmetic of src/ledger and execution_sim"),
    ("S12.0.07", "Forced liquidation", "reuse + new", "funding.forced_liquidation (closed form with penalty, feasibility and lender loss); agents.simulate; src/engine lifecycle reused through the engine cross-check"),
    ("S12.0.08", "Collateral constraints", "reuse + new", "funding.collateral_state / margin_call_price; margin_call_price equals the p_star that src/execution_sim/scenarios.margin_liquidation checks the event engine against"),
    ("S12.0.09", "Cash-flow stress", "reuse + new", "funding.cashflow_waterfall (new, with identities) and funding.redemption_event (reuses src/cashflow/redemption.py)"),
    ("S12.0.10", "Cross-asset contagion", "new", "firesale (assets linked by common holders: the B matrix off-diagonal) and the two-asset symmetric closed form"),
    ("S12.0.11", "Network stress propagation", "new", "clearing.fictitious_default (Eisenberg-Noe / Rogers-Veraart), uniqueness_report, gy_bound_check"),
    ("S12.0.12", "CoVaR", "new", "measures.covar_quantreg / covar_empirical (band, exceed) / rolling_covar / bootstrap_covar; closed forms for bivariate normal and Student t"),
    ("S12.0.13", "Marginal Expected Shortfall", "new", "measures.mes_empirical with closed forms (normal, Student t)"),
    ("S12.0.14", "SRISK where required inputs are available", "new", "measures.srisk / srisk_table / lrmes_* (eq. 3, eq. 4 and the exact normal LRMES); inputs USER-SUPPLIED (no market-capitalisation feed on the platform)"),
    ("S12.0.15", "Reverse stress testing", "new", "stress.reverse_stress_linear (closed form), reverse_stress_quadratic (secular equation + SLSQP), bounds"),
    ("S12.0.16", "Liquidity-adjusted VaR and ES", "reuse + new", "liquidity.lvar_exogenous (Bangia et al.) and lvar_endogenous (priced with src/algo/liquidation.py)"),
    ("S12.0.17", "Endogenous correlation under stress", "reuse + new", "stress.truncated_correlation_normal / conditional_correlation / copula_joint_tail / regime_mixture_correlation (reuses src/portfolio/cov_advanced.py) and firesale.induced_covariance"),
    ("S12.0.18", "Multi-agent liquidation simulation", "new", "agents.simulate: heterogeneous leverage and margins, clearing and sequential modes, exact conservation, mean-field comparison"),
    ("S12.0.19", "Counterparty exposure propagation", "new", "clearing.furfine_cascade and debtrank (DebtRank-style, defined here)"),
    ("S12.0.20", "Portfolio liquidation horizon estimation", "reuse (verified) + new", "src/algo/liquidation.liquidation_horizon verified against liquidity.horizon_exact; horizon_with_limits adds participation limits, stressed volume and an impact budget"),
    ("S12.0.21", "Integration; calibrated vs hypothetical", "new", "scenario.run: every parameter labelled calibrated (with evidence) or hypothetical; require_calibrated refuses a hypothetical outcome as a forecast"),
]
REFERENCES = {
    "adrian_brunnermeier": {"ref": "Adrian, T. and Brunnermeier, M. K. CoVaR, American Economic Review 106(7):1705-1741 (2016), DOI 10.1257/aer.20120555", "status": "verified (bibliographic record by search); the definition is implemented, no published number reproduced"},
    "acharya_et_al": {"ref": "Acharya, V. V., Pedersen, L. H., Philippon, T. and Richardson, M. Measuring systemic risk, Review of Financial Studies 30(1):2-47 (2017)", "status": "verified (bibliographic record by search); MES defined as in the paper, closed forms derived here"},
    "brownlees_engle": {"ref": "Brownlees, C. and Engle, R. F. SRISK: a conditional capital shortfall measure of systemic risk, Review of Financial Studies 30(1):48-79 (2017)", "status": "verified (record by search; formulas (1), (3), (4) read in the ESRB working paper version); NOT the GARCH-DCC model of the paper"},
    "acharya_engle_richardson": {"ref": "Acharya, V., Engle, R. and Richardson, M. Capital shortfall: a new approach to ranking and regulating systemic risks, American Economic Review 102(3):59-64 (2012)", "status": "verified (record by search); the long-run MES approximation 1 - exp(-18 MES) attributed to it is NOT implemented (not read)"},
    "eisenberg_noe": {"ref": "Eisenberg, L. and Noe, T. H. Systemic risk in financial systems, Management Science 47(2):236-249 (2001), DOI 10.1287/mnsc.47.2.236.9835", "status": "verified (record by search); fictitious default algorithm and fixed point implemented from the model, checked against iteration"},
    "rogers_veraart": {"ref": "Rogers, L. C. G. and Veraart, L. A. M. Failure and rescue in an interbank network, Management Science 59(4):882-898 (2013)", "status": "verified (record by search; abstract only); the bankruptcy-cost clearing map is implemented as described (alpha, beta), the rescue-consortium part is not"},
    "glasserman_young_2015": {"ref": "Glasserman, P. and Young, H. P. How likely is contagion in financial networks?, Journal of Banking and Finance 50:383-399 (2015)", "status": "verified (record by search; working-paper text read for Proposition 1 and its proof, eq. (8)-(10)); the proven inequality is evaluated, its probability bounds for random shocks are not implemented"},
    "glasserman_young_2016": {"ref": "Glasserman, P. and Young, H. P. Contagion in financial networks, Journal of Economic Literature 54(3):779-831 (2016), DOI 10.1257/jel.20151228", "status": "verified (record by search); a survey, cited for context only"},
    "greenwood_landier_thesmar": {"ref": "Greenwood, R., Landier, A. and Thesmar, D. Vulnerable banks, Journal of Financial Economics 115(3):471-485 (2015), DOI 10.1016/j.jfineco.2014.11.006", "status": "verified (record by search; abstract only); the model here follows the described mechanism and is re-derived, not replicated"},
    "duarte_eisenbach": {"ref": "Duarte, F. and Eisenbach, T. M. Fire-sale spillovers and systemic risk, Journal of Finance 76(3):1251-1294 (2021), DOI 10.1111/jofi.13010", "status": "verified (record by search; abstract only); cited for context, its index is NOT implemented"},
    "cifuentes_ferrucci_shin": {"ref": "Cifuentes, R., Ferrucci, G. and Shin, H. S. Liquidity risk and contagion, Journal of the European Economic Association 3(2-3):556-566 (2005)", "status": "verified (record by search; abstract only); cited for context, its model is NOT implemented"},
    "brunnermeier_pedersen": {"ref": "Brunnermeier, M. K. and Pedersen, L. H. Market liquidity and funding liquidity, Review of Financial Studies 22(6):2201-2238 (2009)", "status": "verified (record by search; abstract only); the margin / depth decomposition here is a stylised reduced form, not their model"},
    "bangia_et_al": {"ref": "Bangia, A., Diebold, F. X., Schuermann, T. and Stroughair, J. D. Modeling liquidity risk, with implications for traditional market risk measurement and management (Wharton FIC working paper 99-06 / NYU Stern FIN-99-062, 1999)", "status": "verified (working-paper record by search; abstract only); the additive exogenous cost LVaR = VaR + COL is implemented from that description"},
    "furfine": {"ref": "Furfine, C. H. Interbank exposures: quantifying the risk of contagion, Journal of Money, Credit and Banking 35(1):111-128 (2003)", "status": "verified (record by search); the sequential cascade is implemented from the standard description"},
    "battiston": {"ref": "Battiston, S., Puliga, M., Kaushik, R., Tasca, P. and Caldarelli, G. DebtRank: too central to fail?, Scientific Reports 2:541 (2012)", "status": "verified (record by search); the algorithm implemented is defined in this repository and was NOT checked against the paper's text"},
    "forbes_rigobon": {"ref": "Forbes, K. J. and Rigobon, R. No contagion, only interdependence: measuring stock market comovements, Journal of Finance 57(5):2223-2261 (2002)", "status": "verified (record by search; abstract only); the adjustment formula is applied as stated in the docs, assumptions not re-derived"},
    "almgren_chriss": {"ref": "Almgren, R. and Chriss, N. Optimal execution of portfolio transactions, Journal of Risk 3(2):5-39 (2001)", "status": "verified in the execution workstream (RESEARCH_REGISTRY.md); only its variance formula sum x_k^2 is reused as a check"},
}
LIMITATIONS = [
    "Simulated systemic cascades illustrate mechanisms. They are not predictions, not calibrated to any market, and not evidence about any institution.",
    "The platform holds no market depth, haircut, margin schedule, funding, balance-sheet or bid/ask history: those parameters are HYPOTHETICAL unless you supply evidence. Only volatility and correlation can be calibrated, from the bundled daily prices.",
    "CoVaR and MES are statistical associations in the tail; they say nothing about causation. The quantile-regression CoVaR assumes a linear conditional quantile; the empirical versions use few observations in the tail.",
    "SRISK inputs (market capitalisation, debt, the prudential ratio k and the market decline) are user-supplied; LRMES here is an iid-return model, not the paper's GARCH-DCC simulation. The paper's closed-form approximation (eq. 4) OVERstates the exact arithmetic LRMES for long horizons, as the paper itself says (a negative approximation error, for short-horizon use only); an overstated LRMES overstates SRISK (conservative).",
    "The fire-sale model is linear in the impact, one-sided and deterministic; institutions are passive leverage targeters with pro-rata sales and there is no strategic behaviour, no recovery of prices and no information. Sequential and clearing timings give different outcomes.",
    "Eisenberg-Noe clearing assumes pro-rata payment, a single maturity and no seniority; the Glasserman-Young check evaluates a proven inequality and not probabilities of contagion.",
    "The reverse stress test rests on a Gaussian elliptical distribution of factor shocks: its plausibility numbers say nothing about fat tails or regime changes.",
    "No empirical validation against any historical crisis is made: Blocked for lack of institution-level data in the platform.",
]
PARAM_TYPES = {k: ("int" if v[3] else "float", v[1], v[2], v[0], v[4], v[5], v[6]) for k, v in sc.PARAMS.items()}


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


def _nboot(body: dict) -> int:
    """0 (no bootstrap) or a whole number from 2 to the cap: one resample has no interval and no standard error; 200 or more is advisable."""
    n = _num(body, "n_boot", 0, 0, CAPS["n_boot"], integer=True)
    if n == 1:
        raise ApiError("n_boot must be 0 (none) or at least 2; use 200 or more for a usable interval")
    return n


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


def _only(body, allowed: set, path: str) -> None:
    if not isinstance(body, dict):
        raise ApiError(f"{path} takes a JSON object")
    extra = set(body) - allowed
    if extra:
        raise ApiError(f"{path} has no setting {sorted(extra)[0]!r}; it takes {sorted(allowed)}")


def _vec(body: dict, key: str, lo_n: int, hi_n: int, positive: bool = False, nonneg: bool = False, default=None) -> list[float]:
    v = body.get(key, default)
    if not isinstance(v, list) or not lo_n <= len(v) <= hi_n:
        raise ApiError(f"{key} must be a list of {lo_n} to {hi_n} numbers")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or (positive and not float(x) > 0) or (nonneg and float(x) < 0):
            raise ApiError(f"{key} must hold finite {'positive ' if positive else 'non-negative ' if nonneg else ''}numbers")
        out.append(float(x))
    return out


def _mat(body: dict, key: str, max_rows: int, max_cols: int, nonneg: bool = False, square: bool = False, default=None) -> np.ndarray:
    v = body.get(key, default)
    if not isinstance(v, list) or not 1 <= len(v) <= max_rows or not all(isinstance(r, list) for r in v):
        raise ApiError(f"{key} must be a matrix: a list of 1 to {max_rows} rows, each a list of numbers")
    w = len(v[0])
    if not 1 <= w <= max_cols or any(len(r) != w for r in v) or len(v) * w > 160_000:
        raise ApiError(f"{key} rows must all have the same length (1 to {max_cols}) and at most 160,000 entries")
    for r in v:
        for x in r:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or (nonneg and float(x) < 0):
                raise ApiError(f"{key} must hold finite {'non-negative ' if nonneg else ''}numbers")
    a = np.array(v, dtype=float)
    if square and a.shape[0] != a.shape[1]:
        raise ApiError(f"{key} must be square")
    return a


def _scalar_or_list(body: dict, key: str, n: int, default, lo: float, hi: float):
    v = body.get(key, default)
    if isinstance(v, list):
        if len(v) != n:
            raise ApiError(f"{key} must be one number or a list of {n}")
        return [_num({key: x}, key, 0, lo, hi) for x in v]
    return _num({key: v}, key, default, lo, hi)


def _inflow(L: np.ndarray, pbar: np.ndarray) -> np.ndarray:
    """What each node receives when everyone pays in full: ``sum_j pbar_j a_ji = sum_j L_ji``."""
    return L.sum(axis=0)


class SystemicApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/systemic/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {"/api/systemic/" + n: self._route(n) for n in ("measure", "liquidity", "stress", "firesale", "clearing", "agents", "collateral", "scenario")}

    # ------------------------------------------------------------------------------------------------------------------------------ plumbing
    def _route(self, name: str):
        run = getattr(self, "_run_" + name)
        est = getattr(self, "_est_" + name, None)

        def route(body):
            try:
                if not isinstance(body, dict):
                    raise ApiError(f"/api/systemic/{name} takes a JSON object")
                if est is None:
                    return run(body)
                seconds = est(body)
                if seconds > JOB_SECONDS:
                    raise ApiError(f"that request would take about {seconds:.0f} s (limit {JOB_SECONDS:.0f} s): use fewer observations, bootstraps, agents or assets")
                if seconds <= SYNC_SECONDS:
                    return run(body)
                return self.app.submit_task(f"systemic: {name} (~{seconds:.0f} s)", lambda progress: run(body))
            except ApiError:
                raise
            except (ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError, MemoryError) as error:
                raise ApiError(str(error)) from None
        return route

    @staticmethod
    def _env(kind: str, data: dict, source: str, warnings=None, notes=None) -> dict:
        return clean(common.envelope(kind, data, {"result": source}, warnings, None, notes))

    def _platform_returns(self):
        prices = self.app.builder.default_bundle().prices
        return prices.pct_change().iloc[1:]

    # ------------------------------------------------------------------------------------------------------------------------------ catalog
    def catalog(self, query=None) -> dict:
        try:
            tickers = sorted(str(c) for c in self._platform_returns().columns)
        except Exception:
            tickers = []
        data = {"rows": [{"id": i, "label": l, "provenance": p, "where": w} for i, l, p, w in ROWS], "parameters": [{"name": k, "type": v[0], "low": v[1], "high": v[2], "default": v[3], "unit": v[4], "component": v[5], "label": v[6]}
                                                                                                                  for k, v in PARAM_TYPES.items()],
                "evidence_keys": list(sc.EVIDENCE_KEYS), "statuses": ["calibrated", "hypothetical"], "references": REFERENCES, "limitations": LIMITATIONS, "platform_tickers": tickers, "limits": {**CAPS, "sync_seconds": SYNC_SECONDS, "job_seconds": JOB_SECONDS}}
        return self._env("systemic_catalog", data, "platform", None, ["A simulated systemic cascade is an illustration of a mechanism, never a prediction.",
                                                                         "Every scenario parameter is HYPOTHETICAL unless calibration evidence (source, data window, method, error) is supplied; a hypothetical outcome is refused as a forecast."])

    # ------------------------------------------------------------------------------------------------------------------------------ data for the measures
    def _pair(self, body: dict):
        src = _choice(body, "source", ("simulated", "platform", "user"), "simulated")
        if src == "simulated":
            fam = _choice(body, "family", ("normal", "student"), "normal")
            n = _num(body, "n_obs", 1500, 100, CAPS["n_obs"], integer=True)
            rho = _num(body, "rho", 0.6, -0.99, 0.99)
            sx, sy = _num(body, "sd_x", 0.01, 1e-6, 1.0), _num(body, "sd_y", 0.015, 1e-6, 1.0)
            mx, my = _num(body, "mu_x", 0.0, -0.1, 0.1), _num(body, "mu_y", 0.0, -0.1, 0.1)
            nu = _num(body, "nu", 5.0, 2.05, 200.0)
            seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
            rng = np.random.default_rng(seed)
            z = rng.standard_normal((n, 2))
            x0, y0 = z[:, 0], rho * z[:, 0] + math.sqrt(1 - rho * rho) * z[:, 1]
            if fam == "student":
                w = np.sqrt(nu / rng.chisquare(nu, n))
                x0, y0 = x0 * w, y0 * w
            world = {"family": fam, "rho": rho, "sd_x": sx, "sd_y": sy, "mu_x": mx, "mu_y": my, "nu": nu if fam == "student" else None, "seed": seed}
            return mx + sx * x0, my + sy * y0, "simulated", f"SIMULATED: {n} draws of a bivariate {fam} world (rho {rho:g}), seed {seed}", world
        if src == "platform":
            frame = self._platform_returns()
            cols = [str(c) for c in frame.columns]
            xt, yt = str(body.get("x_ticker", "EW")), str(body.get("y_ticker", cols[0] if cols else "EW"))
            if (xt != "EW" and xt not in cols) or (yt != "EW" and yt not in cols) or (xt == yt and xt != "EW"):
                raise ApiError(f"x_ticker and y_ticker are 'EW' (the equal-weighted average of the other bundled tickers) or two different tickers of {cols}")

            def get(t, other):
                if t != "EW":
                    return frame[t]
                rest = [c for c in cols if c != other]
                if not rest:
                    raise ApiError("an equal-weighted average needs at least one other bundled ticker")
                return frame[rest].mean(axis=1)

            x, y = get(xt, yt), get(yt, xt)
            both = x.to_frame("x").join(y.to_frame("y")).dropna()
            rows = _num(body, "rows", min(len(both), 1500), 100, CAPS["n_obs"], integer=True)
            both = both.iloc[-rows:]
            return both["x"].to_numpy(), both["y"].to_numpy(), "platform", f"HISTORICAL daily returns of {xt} (x) and {yt} (y) from the platform's bundled price files, {both.index[0].date()} to {both.index[-1].date()} ({len(both)} days)", None
        x = np.array(_vec(body, "x", 50, CAPS["n_obs"]))
        y = np.array(_vec(body, "y", 50, CAPS["n_obs"]))
        if len(x) != len(y):
            raise ApiError("x and y must have the same length")
        return x, y, "user_file", f"your {len(x)} paired observations", None

    # ------------------------------------------------------------------------------------------------------------------------------ measures
    MEASURE_KEYS = {"kind", "source", "family", "n_obs", "rho", "sd_x", "sd_y", "mu_x", "mu_y", "nu", "seed", "x_ticker", "y_ticker", "rows", "x", "y", "q", "method", "n_boot", "block", "window", "step", "half_width",
                    "firms", "k", "sd_m", "sd_i", "h", "decline", "n_sim", "lrmes_method"}

    def _est_measure(self, body: dict) -> float:
        _only(body, self.MEASURE_KEYS, "/api/systemic/measure")
        kind = _choice(body, "kind", ("covar", "rolling_covar", "mes", "lrmes", "srisk"), "covar")
        if kind in ("covar", "rolling_covar", "mes"):
            n = _num(body, "n_obs", 1500, 100, CAPS["n_obs"], integer=True) if body.get("source", "simulated") == "simulated" else len(body.get("x", [])) or CAPS["n_obs"]
            per = 1.5e-4 * (n / 1000.0) ** 1.7 + 0.01
            if kind == "covar":
                m = _choice(body, "method", ("quantreg", "empirical_band", "empirical_exceed", "all"), "all")
                nb = _nboot(body)
                return per * (1 + nb) * (3.0 if nb else 1.0) if m in ("quantreg", "all") else 0.002 * (1 + nb) + 0.01
            if kind == "rolling_covar":
                w = _num(body, "window", 250, 100, CAPS["n_obs"], integer=True)
                step = _num(body, "step", 5, 1, 500, integer=True)
                windows = max(n - w, 0) // step + 1
                return windows * (1.5e-4 * (w / 1000.0) ** 1.7 + 0.01) if body.get("method", "empirical") == "quantreg" else windows * 0.002
            return 0.5 + 0.002 * _nboot(body)
        if kind == "lrmes":
            return 2e-7 * _num(body, "n_sim", 400000, 1000, 4_000_000, integer=True) * (1 + (_num(body, "h", 126, 1, 2000, integer=True) if body.get("nu") is not None else 0)) + 0.1
        return 0.05

    def _run_measure(self, body: dict) -> dict:
        _only(body, self.MEASURE_KEYS, "/api/systemic/measure")
        kind = _choice(body, "kind", ("covar", "rolling_covar", "mes", "lrmes", "srisk"), "covar")
        if kind == "lrmes":
            return self._lrmes(body)
        if kind == "srisk":
            return self._srisk(body)
        q = _num(body, "q", 0.05, 0.005, 0.25)
        x, y, origin, desc, world = self._pair(body)
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        warn = ["the estimates are statistical ASSOCIATIONS between tail returns, not causal effects"]
        if kind == "mes":
            nb = _nboot(body)
            r = ms.mes_empirical(x, y, q, nb, seed, _num(body, "block", 1, 1, 60, integer=True))
            data = {"view": "mes", "description": desc, "result": r, "convention": "x is the CONDITIONING series (the market), y the firm: MES = -E[y | x <= q-quantile of x] (positive = a loss)"}
            if world:
                sd = world["sd_y"]
                truth = ms.mes_normal(world["mu_y"], sd, world["rho"], q) if world["family"] == "normal" else ms.mes_student(world["mu_y"], sd, world["rho"], world["nu"], q)
                data["truth"] = {"mes": truth, "family": world["family"], "note": "closed form of the simulated world"}
            return self._env("systemic_mes", data, origin, warn, ["MES of Acharya et al.: the average firm return on the market's worst q days, sign flipped"])
        if kind == "rolling_covar":
            r = ms.rolling_covar(x, y, q, _num(body, "window", 250, 100, CAPS["n_obs"], integer=True), _num(body, "step", 5, 1, 500, integer=True), _choice(body, "method", ("empirical", "quantreg"), "empirical"))
            return self._env("systemic_rolling_covar", {"view": "rolling_covar", "description": desc, "result": r, "point_in_time": "the value at index t uses only observations up to and including t (checked by rewriting the future in the tests)"},
                             origin, warn, ["rolling windows overlap: neighbouring values are strongly dependent"])
        method = _choice(body, "method", ("quantreg", "empirical_band", "empirical_exceed", "all"), "all")
        out = {}
        hw = _num(body, "half_width", None, 0.001, 0.499, nullable=True)
        if method in ("quantreg", "all"):
            out["quantreg"] = ms.covar_quantreg(x, y, q)
        if method in ("empirical_band", "all"):
            out["empirical_band"] = ms.covar_empirical(x, y, q, "band", hw)
        if method in ("empirical_exceed", "all"):
            out["empirical_exceed"] = ms.covar_empirical(x, y, q, "exceed", hw)
        nb = _nboot(body)
        if nb:
            blk = _num(body, "block", 1, 1, 60, integer=True)
            out["bootstrap"] = {m: ms.bootstrap_covar(x, y, q, "quantreg" if m == "quantreg" else "empirical", nb, seed, blk, **({} if m == "quantreg" else {"condition": "exceed" if m.endswith("exceed") else "band"})) for m in out if m != "bootstrap"}
        data = {"view": "covar", "description": desc, "estimates": out, "convention": "x conditions (the institution), y is the system: CoVaR = q-quantile of y given x at its q-quantile (negative = a loss); DeltaCoVaR = CoVaR(x at VaR) - CoVaR(x at its median)"}
        if world:
            if world["family"] == "normal":
                t = ms.covar_normal(world["mu_x"], world["sd_x"], world["mu_y"], world["sd_y"], world["rho"], q)
                t["exceed_event_covar"] = ms.covar_exceed_normal(world["mu_x"], world["sd_x"], world["mu_y"], world["sd_y"], world["rho"], q)
            else:
                t = ms.covar_student(world["mu_x"], world["sd_x"], world["mu_y"], world["sd_y"], world["rho"], world["nu"], q)
            data["truth"] = {**t, "family": world["family"], "note": "closed forms of the simulated world; the quantile-regression and band estimators target covar and delta_covar, the exceed estimator targets exceed_event_covar (normal only)"}
        return self._env("systemic_covar", data, origin, warn, ["quantile regression is a linear programme solved exactly (HiGHS); empirical versions use the observations near the conditioning event"])

    def _lrmes(self, body: dict) -> dict:
        sd_m, sd_i = _num(body, "sd_m", 0.015, 1e-4, 0.2), _num(body, "sd_i", 0.02, 1e-4, 0.3)
        rho = _num(body, "rho", 0.7, -0.99, 0.99)
        h = _num(body, "h", 126, 1, 2000, integer=True)
        decline = _num(body, "decline", 0.40, 0.02, 0.9)
        nu = _num(body, "nu", None, 2.05, 200.0, nullable=True)
        out = {"exact_normal": ms.lrmes_exact_normal(sd_m, sd_i, rho, h, decline), "static_equation_4": ms.lrmes_static_normal(sd_m, sd_i, rho, h, decline)}
        out["static_minus_exact"] = out["static_equation_4"] - out["exact_normal"]
        out["static_as_log_loss_converted"] = 1.0 - math.exp(-out["static_equation_4"])
        out["simulated"] = ms.lrmes_simulated(sd_m, sd_i, rho, h, decline, _num(body, "n_sim", 400000, 1000, 4_000_000, integer=True), _num(body, "seed", 0, 0, 10 ** 6, integer=True), nu)
        return self._env("systemic_lrmes", {"view": "lrmes", "result": out, "inputs": {"sd_m": sd_m, "sd_i": sd_i, "rho": rho, "h": h, "decline": decline, "nu": nu},
                                            "note": "iid daily log returns with zero mean; equation (4) of Brownlees and Engle is the expected h-period LOG return, so it can exceed the exact arithmetic LRMES (reported)"},
                         "simulated", ["all inputs are ASSUMED volatilities and correlation, not estimates; the model is iid, not GARCH-DCC"], None)

    def _srisk(self, body: dict) -> dict:
        k = _num(body, "k", 0.08, 0.01, 0.5)
        raw = body.get("firms")
        if not isinstance(raw, list) or not 1 <= len(raw) <= CAPS["firms"]:
            raise ApiError(f"firms must be a list of 1 to {CAPS['firms']} objects {{name, equity, debt, lrmes}}")
        firms, capped = [], []
        for f in raw:
            if not isinstance(f, dict) or set(f) - {"name", "equity", "debt", "lrmes", "sd_i", "rho"}:
                raise ApiError("each firm is an object with name, equity (market capitalisation), debt and lrmes (or sd_i and rho with the market settings)")
            name = f.get("name")
            if not isinstance(name, str) or not name or len(name) > 60:
                raise ApiError("each firm needs a name of at most 60 characters")
            lr = f.get("lrmes")
            if lr is None:
                method = _choice(body, "lrmes_method", ("exact_normal", "static_normal"), "exact_normal")
                if "sd_i" not in f:
                    raise ApiError(f"firm {name}: give lrmes, or sd_i and rho (with sd_m, h and decline) to compute it")
                fn = ms.lrmes_exact_normal if method == "exact_normal" else ms.lrmes_static_normal
                lr = fn(_num(body, "sd_m", 0.015, 1e-4, 0.2), _num(f, "sd_i", 0.02, 1e-4, 0.3), _num(f, "rho", 0.7, -0.99, 0.99), _num(body, "h", 126, 1, 2000, integer=True), _num(body, "decline", 0.40, 0.02, 0.9))
                raw_lr = float(lr)
                lr = min(max(raw_lr, 0.0), 1.0)
                if raw_lr > 1.0 or raw_lr < 0.0:
                    capped.append({"name": name, "formula_value": raw_lr, "used": lr})
            else:
                lr = _num({"lrmes": lr}, "lrmes", None, 0.0, 1.0)
            firms.append({"name": name, "equity": _num(f, "equity", None, 1e-9, 1e15), "debt": _num(f, "debt", None, 0.0, 1e15), "lrmes": lr})
        r = ms.srisk_table(firms, k)
        cap_warn = [f"LRMES of {c['name']} CAPPED at {c['used']:g}: the formula gave {c['formula_value']:.4g}, which is an expected LOG loss and so can exceed 100% while an arithmetic loss cannot; SRISK uses the capped value "
                    f"(for a value above 1 the cap makes SRISK smaller than the uncapped formula would)" for c in capped]
        return self._env("systemic_srisk", {"view": "srisk", "result": r, "lrmes_capped": capped, "inputs_status": "USER-SUPPLIED: market capitalisation, debt, lrmes (or the volatilities and correlation behind it), k and the market decline are not read from the platform",
                                           "formula": "SRISK = k D - (1 - k) W (1 - LRMES); aggregate = sum of the positive parts"}, "user_file",
                         cap_warn + ["a negative SRISK is a capital SURPLUS and is not netted against other firms' shortfalls", "SRISK is a conditional expectation under the supplied LRMES: it is not a forecast of a bailout"], None)

    # ------------------------------------------------------------------------------------------------------------------------------ liquidity
    LIQ_KEYS = {"kind", "mode", "values", "vols", "correlation", "cov", "spread_mean", "spread_sd", "alpha", "horizon", "spread_quantile", "spread_correlation", "adv", "participation", "adv_haircut", "vol_multiplier",
                "eta", "beta", "gamma", "spread", "shares", "cost_budget_bps", "sigma_daily"}

    def _cov(self, body: dict, n: int) -> np.ndarray:
        if body.get("cov") is not None:
            c = _mat(body, "cov", n, n, square=True)
            if c.shape != (n, n):
                raise ApiError(f"cov must be {n} x {n}")
            return c
        vols = _vec(body, "vols", n, n, positive=True)
        rho = _num(body, "correlation", 0.3, -0.05, 0.99)
        v = np.array(vols)
        return rho * np.outer(v, v) + (1 - rho) * np.diag(v ** 2)

    def _run_liquidity(self, body: dict) -> dict:
        _only(body, self.LIQ_KEYS, "/api/systemic/liquidity")
        kind = _choice(body, "kind", ("lvar", "horizon"), "lvar")
        values = _vec(body, "values", 1, CAPS["positions"])
        n = len(values)
        if kind == "horizon":
            adv = _vec(body, "adv", n, n, nonneg=True)
            part = _scalar_or_list(body, "participation", n, 0.10, 1e-4, 1.0)
            shares = _vec(body, "shares", 1, 8, default=[0.5, 0.9, 0.99, 1.0])
            if any(not 0 <= s <= 1 for s in shares):
                raise ApiError("each share must be between 0 and 1")
            hh = _num(body, "adv_haircut", 0.0, 0.0, 0.95)
            budget = _num(body, "cost_budget_bps", None, 0.1, 10_000.0, nullable=True)
            sig = _vec(body, "sigma_daily", n, n, positive=True) if budget is not None else None
            lim = lq.horizon_with_limits(values, adv, part, tuple(shares), hh, budget, sig, _scalar_or_list(body, "spread", n, 0.0004, 0.0, 1.0), _num(body, "eta", 0.142, 0.0, 10.0), _num(body, "beta", 0.6, 0.1, 2.0), _num(body, "gamma", 0.30, 0.0, 5.0))
            data = {"view": "horizon", "with_limits": lim}
            if not isinstance(part, list) and budget is None and hh == 0.0:
                data["verification"] = lq.compare_with_existing_horizon(values, adv, float(part), tuple(s for s in shares if s < 1.0) or (0.5,))
            return self._env("systemic_horizon", data, "user_file", ["a position with no volume never liquidates (infinite horizon)", "the exact horizon is the inverse of F(t) = sum_i min(x_i, r_i t); the platform's bisection is compared when no limit or haircut is applied"], None)
        mode = _choice(body, "mode", ("exogenous", "endogenous"), "exogenous")
        cov = self._cov(body, n)
        alpha = _num(body, "alpha", 0.99, 0.9, 0.9999)
        if mode == "exogenous":
            r = lq.lvar_exogenous(values, cov, _scalar_or_list(body, "spread_mean", n, 0.001, 0.0, 1.0), _scalar_or_list(body, "spread_sd", n, 0.0005, 0.0, 1.0), alpha, _num(body, "horizon", 1, 1, 250, integer=True),
                                  _num(body, "spread_quantile", None, 0.0, 10.0, nullable=True), _num(body, "spread_correlation", 1.0, 0.0, 1.0))
            return self._env("systemic_lvar", {"view": "lvar", "mode": mode, "result": r, "spread_moments_status": "USER-SUPPLIED / ASSUMED: the platform holds no bid/ask history"}, "user_file",
                             ["LES is an upper bound: it adds two tail expectations", "parametric normal VaR: no fat tails, no volatility clustering"], ["Bangia et al.: LVaR = VaR + cost of liquidation, the cost being half the spread at its tail quantile"])
        adv = _vec(body, "adv", n, n, nonneg=True)
        r = lq.lvar_endogenous(values, cov, adv, None, alpha, _scalar_or_list(body, "participation", n, 0.10, 1e-4, 1.0), _scalar_or_list(body, "spread", n, 0.0004, 0.0, 1.0), _num(body, "eta", 0.142, 0.0, 10.0),
                               _num(body, "beta", 0.6, 0.1, 2.0), _num(body, "gamma", 0.30, 0.0, 5.0), _num(body, "adv_haircut", 0.0, 0.0, 0.95), _num(body, "vol_multiplier", 1.0, 0.1, 10.0))
        return self._env("systemic_lvar", {"view": "lvar", "mode": mode, "result": r, "impact_parameters_status": "ASSUMED platform defaults of src/algo/liquidation.py unless you set them: not calibrated to any market"}, "user_file",
                         ["the cost model has no cross-position impact term", "timing risk uses the normal quantile of the value still held after each day"], None)

    # ------------------------------------------------------------------------------------------------------------------------------ stress
    STRESS_KEYS = {"kind", "mode", "vols", "correlation", "cov", "exposures", "loss", "delta", "gamma", "bounds", "seed", "source", "family", "n_obs", "rho", "sd_x", "sd_y", "mu_x", "mu_y", "nu", "x_ticker", "y_ticker", "rows",
                   "x", "y", "q", "qs", "weights", "regimes", "variance_ratio", "rho_conditional"}

    def _est_stress(self, body: dict) -> float:
        _only(body, self.STRESS_KEYS, "/api/systemic/stress")
        if _choice(body, "kind", ("reverse", "correlation", "copula", "mixture", "forbes_rigobon"), "reverse") == "reverse" and _choice(body, "mode", ("linear", "quadratic"), "linear") == "quadratic":
            n = len(body.get("exposures", [])) or 1
            return 0.5 + 6e-4 * min(n, CAPS["factors"]) ** 2.2 if n <= CAPS["factors"] else 1e9
        return 0.05

    def _run_stress(self, body: dict) -> dict:
        _only(body, self.STRESS_KEYS, "/api/systemic/stress")
        kind = _choice(body, "kind", ("reverse", "correlation", "copula", "mixture", "forbes_rigobon"), "reverse")
        if kind == "reverse":
            w = _vec(body, "exposures", 1, CAPS["factors"])
            n = len(w)
            cov = self._cov(body, n)
            loss = _num(body, "loss", None, 1e-12, 1e15)
            mode = _choice(body, "mode", ("linear", "quadratic"), "linear")
            bounds = _vec(body, "bounds", n, n, positive=True) if body.get("bounds") is not None else None
            if mode == "linear" and bounds is None:
                r = st.reverse_stress_linear(cov, w, loss)
                chk = st.reverse_stress_linear_numeric(cov, w, loss, seed=_num(body, "seed", 0, 0, 10 ** 6, integer=True))
                r["numeric_check"] = None if not chk["numeric"] else {"mahalanobis": chk["numeric"]["mahalanobis"], "max_abs_shock_difference": float(np.max(np.abs(np.asarray(chk["numeric"]["shock"]) - r["shock"])))}
            elif mode == "linear":
                r = st.reverse_stress_linear_numeric(cov, w, loss, bounds, seed=_num(body, "seed", 0, 0, 10 ** 6, integer=True))
            else:
                g = _mat(body, "gamma", n, n, square=True)
                if g.shape != (n, n):
                    raise ApiError(f"gamma must be {n} x {n}")
                dl = _vec(body, "delta", n, n, default=w)
                r = st.reverse_stress_quadratic(cov, dl, g, loss, bounds, seed=_num(body, "seed", 0, 0, 10 ** 6, integer=True))
            return self._env("systemic_reverse_stress", {"view": "reverse", "mode": mode, "result": r, "assumption": "Gaussian elliptical factor shocks with the covariance you supply; plausibility is a Gaussian statement",
                                                          "status": "HYPOTHETICAL: the factor covariance and exposures are inputs, not estimates"}, "user_file", ["the minimum-norm shock is the most PLAUSIBLE shock with that loss, not the most likely crisis"], None)
        if kind == "copula":
            qs = _vec(body, "qs", 1, 6, positive=True, default=[0.05, 0.01, 0.001])
            return self._env("systemic_copula", {"view": "copula", "result": st.copula_joint_tail(_num(body, "rho", 0.5, -0.99, 0.99), _num(body, "nu", 4.0, 2.05, 200.0), tuple(qs))}, "simulated",
                             ["a Gaussian copula has no tail dependence however high the correlation"], None)
        if kind == "forbes_rigobon":
            return self._env("systemic_forbes_rigobon", {"view": "forbes_rigobon", "result": {"adjusted": st.forbes_rigobon_adjust(_num(body, "rho_conditional", 0.6, -0.99, 0.99), _num(body, "variance_ratio", 3.0, 1e-3, 1e4))}}, "user_file",
                             ["the adjustment assumes the one-factor heteroskedasticity structure of the paper, no omitted variables and no endogeneity"], None)
        if kind == "mixture":
            regs = body.get("regimes")
            if not isinstance(regs, list) or not 2 <= len(regs) <= 5:
                raise ApiError("regimes must be a list of 2 to 5 objects {vols, correlation}")
            covs = []
            for r in regs:
                if not isinstance(r, dict) or set(r) - {"vols", "correlation"}:
                    raise ApiError("each regime is an object with vols and correlation")
                v = np.array(_vec(r, "vols", 2, CAPS["factors"], positive=True))
                c = _num(r, "correlation", 0.3, -0.05, 0.99)
                covs.append(c * np.outer(v, v) + (1 - c) * np.diag(v ** 2))
            if len({c.shape for c in covs}) != 1:
                raise ApiError("every regime needs the same number of assets")
            return self._env("systemic_mixture", {"view": "mixture", "result": st.regime_mixture_correlation(_vec(body, "weights", len(covs), len(covs), nonneg=True), covs)}, "simulated",
                             ["the regimes' volatilities, correlations and weights are HYPOTHETICAL inputs"], None)
        x, y, origin, desc, world = self._pair(body)
        r = st.conditional_correlation(x, y, _num(body, "q", 0.05, 0.01, 0.25))
        data = {"view": "correlation", "description": desc, "result": r}
        if world and world["family"] == "normal":
            data["truth"] = st.truncated_correlation_normal(world["rho"], r["q"])
            data["truth"]["note"] = "the simulated world has a CONSTANT correlation: any tail correlation below it is selection bias, not a change in dependence"
        return self._env("systemic_correlation", data, origin, ["a tail correlation below the unconditional one is expected even with constant correlation (truncation)"], None)

    # ------------------------------------------------------------------------------------------------------------------------------ fire sales
    FS_KEYS = {"kind", "system", "shock", "shock_first", "margin_sensitivity", "n_agents", "position", "margin", "depth", "rounds", "B0", "phi", "x0", "k", "margin_increase", "depth_factor", "B", "sigma0", "max_overlap_rows"}

    def _system(self, body: dict):
        s = body.get("system", {})
        if not isinstance(s, dict):
            raise ApiError("system must be an object")
        if "holdings" in s:
            _only(s, {"holdings", "debt", "depth"}, "system")
            H = _mat(s, "holdings", fs.MAX_N, fs.MAX_M, nonneg=True)
            n, m = H.shape
            return H, np.array(_vec(s, "debt", n, n, nonneg=True)), np.array(_vec(s, "depth", m, m, positive=True)), "user_file"
        _only(s, {"n_agents", "n_assets", "seed", "position", "size_sigma", "margin_low", "margin_high", "concentration", "depth_total"}, "system")
        n_a, n_m = _num(s, "n_agents", 40, 2, CAPS["agents"], integer=True), _num(s, "n_assets", 4, 1, CAPS["assets"], integer=True)
        lo, hi = _num(s, "margin_low", 0.15, 0.02, 0.9), _num(s, "margin_high", 0.30, 0.02, 0.9)
        if lo > hi:
            raise ApiError("margin_low must not exceed margin_high")
        pop = ag.draw_population(n_a, n_m, _num(s, "seed", 0, 0, 10 ** 6, integer=True), _num(s, "position", 100.0, 1.0, 1e9), _num(s, "size_sigma", 0.5, 0.0, 2.0), lo, hi, 0.0, _num(s, "concentration", 2.0, 0.1, 100.0))
        depth = np.full(n_m, _num(s, "depth_total", 40000.0, 1.0, 1e12) / n_m)
        return pop["holdings"], pop["holdings"].sum(axis=1) * (1 - pop["margin0"]), depth, "simulated"

    def _shock(self, body: dict, m: int) -> np.ndarray:
        if body.get("shock") is not None:
            v = np.array(_vec(body, "shock", m, m))
            if np.any(v <= -1):
                raise ApiError("a shock of -100% or worse leaves no price")
            return v
        r0 = np.zeros(m)
        r0[0] = _num(body, "shock_first", -0.05, -0.9, 0.9)
        return r0

    def _est_firesale(self, body: dict) -> float:
        _only(body, self.FS_KEYS, "/api/systemic/firesale")
        s = body.get("system", {})
        if isinstance(s, dict) and "holdings" not in s:
            n = _num(s, "n_agents", 40, 2, CAPS["agents"], integer=True)                                  # validated here, so an out-of-range size is refused instead of being sent to a job
            m = _num(s, "n_assets", 4, 1, CAPS["assets"], integer=True)
        elif isinstance(s, dict) and isinstance(s.get("holdings"), list) and s["holdings"] and isinstance(s["holdings"][0], list):
            n, m = len(s["holdings"]), len(s["holdings"][0])
        else:
            return 0.05
        kind = body.get("kind", "linear")
        return 20000 * n * m * 1.2e-8 + 0.05 if kind in ("equilibrium",) else 0.05 + 1e-7 * n * m + 6e-9 * n * n * m

    def _run_firesale(self, body: dict) -> dict:
        _only(body, self.FS_KEYS, "/api/systemic/firesale")
        kind = _choice(body, "kind", ("linear", "equilibrium", "overlap", "spiral", "endogenous", "funding_market", "induced"), "linear")
        warn = ["a simulated cascade illustrates a mechanism: it is not a prediction", "depths, leverages and shocks are HYPOTHETICAL inputs, not calibrated"]
        if kind == "spiral":
            r = fs.margin_spiral(_num(body, "n_agents", 10, 1, 1_000_000, integer=True), _num(body, "position", 100.0, 1e-6, 1e12), _num(body, "margin", 0.25, 0.01, 0.99), _num(body, "depth", 4000.0, 1e-6, 1e15),
                                 _num(body, "shock", -0.05, -0.99, -1e-6), _num(body, "margin_sensitivity", 0.0, 0.0, 50.0), _num(body, "rounds", 25, 1, 500, integer=True))
            return self._env("systemic_margin_spiral", {"view": "spiral", "result": r}, "simulated", warn, ["B < 1 is the stability condition of the linear spiral (closed form); with margin_sensitivity > 0 the funding channel can destabilise a system with B < 1"])
        if kind == "endogenous":
            B0 = _num(body, "B0", 0.5, 0.0, 0.999)
            phi, x0 = _num(body, "phi", 2.0, 0.0, 1000.0), _num(body, "x0", 0.05, 0.0, 1.0)
            r = {"closed_form": fs.endogenous_impact_single(B0, phi, x0), "iteration": fs.endogenous_impact_system([[B0]], [x0], phi), "sqrt_impact": fs.endogenous_impact_sqrt(_num(body, "k", 0.2, 0.0, 10.0), x0)}
            return self._env("systemic_endogenous_impact", {"view": "endogenous", "result": r}, "simulated", warn, ["beyond the critical shock x0* there is no finite fixed point: the model has a tipping point"])
        if kind == "funding_market":
            r = fd.funding_vs_market(_num(body, "n_agents", 10, 1, 1_000_000, integer=True), _num(body, "position", 100.0, 1e-6, 1e12), _num(body, "margin", 0.25, 0.01, 0.9), _num(body, "depth", 4000.0, 1e-6, 1e15),
                                     _num(body, "shock", -0.05, -0.99, -1e-6), _num(body, "margin_increase", 0.05, 0.0, 0.9), _num(body, "depth_factor", 0.5, 0.01, 1.0))
            return self._env("systemic_funding_market", {"view": "funding_market", "result": r}, "simulated", warn, None)
        if kind == "induced":
            B = _mat(body, "B", 20, 20, nonneg=True, square=True)
            s0 = _mat(body, "sigma0", 20, 20, square=True)
            if s0.shape != B.shape:
                raise ApiError("sigma0 must have the size of B")
            return self._env("systemic_induced_cov", {"view": "induced", "result": fs.induced_covariance(B, s0)}, "user_file", warn, None)
        H, debt, depth, origin = self._system(body)
        if H.shape[0] * H.shape[1] > 100_000:
            raise ApiError("at most 100,000 entries in the holdings matrix")
        r0 = self._shock(body, H.shape[1])
        if kind == "overlap":
            om = fs.overlap_matrices(H)
            am = fs.amplification_matrix(H, debt, depth)
            keep = _num(body, "max_overlap_rows", 30, 2, 60, integer=True)
            return self._env("systemic_overlap", {"view": "overlap", "shape": list(H.shape), "overlap_shown_rows": min(keep, H.shape[0]), "min_overlap": om["min_overlap"][:keep, :keep], "cosine": om["cosine"][:keep, :keep],
                                                  "asset_coholding": om["asset_coholding"][:keep, :keep], "holder_concentration": om["holder_concentration"], "mean_min_overlap": float(np.mean(om["min_overlap"])),
                                                  "spectral_radius": am["spectral_radius"], "regime": am["regime"], "eigenvalues": am["eigenvalues"][:20]}, origin, warn, ["overlap_ik = sum_j min(w_ij, w_kj): 1 means identical portfolios"])
        if kind == "linear":
            r = fs.fire_sale_linear(H, debt, depth, r0)
            keep = 40
            data = {"view": "linear", "shape": list(H.shape), "spectral_radius": r["spectral_radius"], "regime": r["regime"], "shock": r0, "first_round": r["first_round"], "total": r["total"], "amplification": r["amplification"],
                    "eigenvalues": r["eigenvalues"][:20], "bank_return_direct": r["bank_return_direct"][:keep], "bank_return_total": r["bank_return_total"][:keep], "bank_sales_total": r["bank_sales_total"][:keep],
                    "indirect_loss_total": r["indirect_loss_total"][:keep], "institutions_shown": min(keep, H.shape[0])}
            return self._env("systemic_fire_sale_linear", data, origin, warn + (["the system is UNSTABLE (spectral radius >= 1): the rounds diverge; see the nonlinear equilibrium"] if r["regime"] != "stable" else []),
                             ["first round = r0 + B r0; total = (I - B)^-1 r0 = the limit of the rounds when the spectral radius is below one"])
        r = fs.equilibrium_fire_sale(H, debt, depth, r0, _num(body, "margin_sensitivity", 0.0, 0.0, 50.0))
        lin = fs.fire_sale_linear(H, debt, depth, r0)
        data = {"view": "equilibrium", "status": r["status"], "iterations": r["iterations"], "returns": r["returns"], "n_defaulted": r["n_defaulted"], "equity_loss_share": r["equity_loss_share"], "sold_by_asset": r["sold_by_asset"],
                "linear_total": lin["total"], "spectral_radius": lin["spectral_radius"], "regime": lin["regime"]}
        return self._env("systemic_fire_sale_equilibrium", data, origin, warn + (["COLLAPSED: a price reached zero"] if r["status"] == "collapsed" else []), ["the greatest fixed point of a map that is monotone while institutions are solvent"])

    # ------------------------------------------------------------------------------------------------------------------------------ clearing
    CL_KEYS = {"kind", "network", "liabilities", "external_liabilities", "external_assets", "outside_assets", "node", "shock", "alpha", "beta", "exposures", "capital", "initial_failures", "lgd", "distress", "max_nodes"}

    def _network(self, body: dict):
        spec = body.get("network")
        if spec is not None:
            if not isinstance(spec, dict):
                raise ApiError("network must be an object")
            _only(spec, {"n", "density", "seed", "liability_scale", "external_share", "asset_cover"}, "network")
            n = _num(spec, "n", 8, 3, CAPS["nodes"], integer=True)
            rng = np.random.default_rng(_num(spec, "seed", 0, 0, 10 ** 6, integer=True))
            dens = _num(spec, "density", 0.4, 0.02, 1.0)
            L = rng.uniform(0.5, 1.5, (n, n)) * _num(spec, "liability_scale", 10.0, 0.01, 1e9) * (rng.random((n, n)) < dens)
            np.fill_diagonal(L, 0.0)
            pbar0 = L.sum(axis=1)
            b = np.full(n, pbar0.mean() * _num(spec, "external_share", 0.5, 0.01, 5.0)) if pbar0.mean() > 0 else np.ones(n)
            pbar = L.sum(axis=1) + b
            c = pbar * _num(spec, "asset_cover", 1.0, 0.1, 3.0) * rng.uniform(0.9, 1.1, n)
            c = np.maximum(c, 1.05 * pbar - _inflow(L, pbar))                                   # solvent by construction: net worth at least 5% of liabilities
            return L, b, c, "simulated"
        L = _mat(body, "liabilities", CAPS["nodes"], CAPS["nodes"], nonneg=True, square=True)
        n = L.shape[0]
        return L, np.array(_vec(body, "external_liabilities", n, n, nonneg=True, default=[0.0] * n)), np.array(_vec(body, "outside_assets", n, n, nonneg=True, default=body.get("external_assets", [0.0] * n))), "user_file"

    def _run_clearing(self, body: dict) -> dict:
        _only(body, self.CL_KEYS, "/api/systemic/clearing")
        kind = _choice(body, "kind", ("clearing", "uniqueness", "gy", "furfine", "debtrank"), "clearing")
        warn = ["a simulated network illustrates a mechanism; the platform holds no institution-level exposure data"]
        if kind in ("furfine", "debtrank"):
            E = _mat(body, "exposures", CAPS["nodes"], CAPS["nodes"], nonneg=True, square=True)
            n = E.shape[0]
            K = np.array(_vec(body, "capital", n, n, positive=True))
            if kind == "furfine":
                init = [int(i) for i in _vec(body, "initial_failures", 1, n)]
                r = cl.furfine_cascade(E, K, init, _num(body, "lgd", 1.0, 0.01, 1.0))
                allr = cl.furfine_all_single_failures(E, K, _num(body, "lgd", 1.0, 0.01, 1.0)) if n <= 120 else None
                return self._env("systemic_furfine", {"view": "furfine", "result": r, "single_failures": allr}, "user_file", warn, ["node i fails when lgd x (exposure to failed nodes) exceeds its capital"])
            return self._env("systemic_debtrank", {"view": "debtrank", "result": cl.debtrank(E, K, _vec(body, "distress", n, n))}, "user_file", warn + ["DebtRank-style propagation defined in this repository; not checked against the paper's text"], None)
        L, b, c, origin = self._network(body)
        n = L.shape[0]
        alpha, beta = _num(body, "alpha", 1.0, 0.0, 1.0), _num(body, "beta", 1.0, 0.0, 1.0)
        e = c.copy()
        if body.get("shock") is not None or kind == "gy":
            node = _num(body, "node", 0, 0, n - 1, integer=True)
            size = _num(body, "shock", float(c[node]) * 0.5, 0.0, float(c[node]) if c[node] > 0 else 0.0)
            if kind == "gy":
                r = cl.gy_bound_check(L, b, c, node, size)
                return self._env("systemic_gy", {"view": "gy", "result": r, "contagion_index": {k: v for k, v in cl.contagion_index(L, b, c).items() if k != "network"}}, origin, warn, ["Glasserman-Young Proposition 1 evaluated on this network: the inequality is a theorem, the check is a computation"])
            e[node] -= size
        if kind == "uniqueness":
            return self._env("systemic_uniqueness", {"view": "uniqueness", "result": cl.uniqueness_report(L, b, e)}, origin, warn, None)
        r = cl.fictitious_default(L, b, e, alpha, beta)
        it = cl.clearing_iteration(L, b, e, alpha, beta)
        data = {"view": "clearing", "n": n, "payments": r["payments"], "pbar": r["pbar"], "shortfall": r["shortfall"], "defaulted": r["defaulted"], "wave": r["wave"], "n_defaulted": r["n_defaulted"], "waves": r["waves"],
                "primary_defaults": r["primary_defaults"], "contagion_defaults": r["contagion_defaults"], "total_shortfall": r["total_shortfall"], "equity": r["equity"], "singular_system": r["singular_system"],
                "iteration_check": {"max_abs_difference": float(np.max(np.abs(it["payments"] - r["payments"]))), "iterations": it["iterations"], "converged": it["converged"]}}
        return self._env("systemic_clearing", data, origin, warn + (["the clearing vector may not be unique here (singular default subsystem): the greatest one is reported"] if r["singular_system"] else []),
                         ["fictitious default algorithm; independent check by the monotone iteration from the full-payment vector"])

    # ------------------------------------------------------------------------------------------------------------------------------ agents
    AG_KEYS = {"n_agents", "n_assets", "seed", "depth_total", "shock", "mode", "rounds", "position", "size_sigma", "margin_low", "margin_high", "maintenance_gap", "concentration"}

    def _est_agents(self, body: dict) -> float:
        _only(body, self.AG_KEYS, "/api/systemic/agents")
        n, m = _num(body, "n_agents", 40, 2, CAPS["agents"], integer=True), _num(body, "n_assets", 4, 1, CAPS["assets"], integer=True)
        r = _num(body, "rounds", 60, 1, CAPS["rounds"], integer=True)
        return 2 * (ag.INNER_ITER * min(r, 4) * n * m * 8e-9 + r * n * m * 5e-8) + 0.1

    def _run_agents(self, body: dict) -> dict:
        _only(body, self.AG_KEYS, "/api/systemic/agents")
        lo, hi = _num(body, "margin_low", 0.15, 0.02, 0.9), _num(body, "margin_high", 0.30, 0.02, 0.9)
        if lo > hi:
            raise ApiError("margin_low must not exceed margin_high")
        r = ag.study(_num(body, "n_agents", 40, 2, CAPS["agents"], integer=True), _num(body, "n_assets", 4, 1, CAPS["assets"], integer=True), _num(body, "seed", 0, 0, 10 ** 6, integer=True),
                     _num(body, "depth_total", 40000.0, 1.0, 1e12), _num(body, "shock", -0.05, -0.9, -1e-6), _choice(body, "mode", ("clearing", "sequential"), "clearing"), _num(body, "rounds", 60, 1, CAPS["rounds"], integer=True),
                     position=_num(body, "position", 100.0, 1.0, 1e9), size_sigma=_num(body, "size_sigma", 0.5, 0.0, 2.0), margin_low=lo, margin_high=hi, maintenance_gap=_num(body, "maintenance_gap", 0.0, 0.0, 0.9),
                     concentration=_num(body, "concentration", 2.0, 0.1, 100.0))
        run = r["run"]
        hist = run["history"]
        data = {"view": "agents", "mode": run["mode"], "returns": run["returns"], "rounds": run["rounds"], "n_insolvent": run["n_insolvent"], "lender_loss": run["lender_loss"], "total_equity_loss_share": run["total_equity_loss_share"],
                "conservation": run["conservation"], "market_maker": run["market_maker"], "history": {"price": hist["price"][:, 0], "sold_dollars": hist["sold_dollars"], "n_selling": hist["n_selling"], "n_insolvent": hist["n_insolvent"]},
                "other_mode": r["other_mode"], "aggregate_solver": r["aggregate_solver"], "linear_theory": r["linear_theory"], "population": r["population"], "n_agents": run["n_agents"], "n_assets": run["n_assets"]}
        return self._env("systemic_agents", data, "simulated", ["SIMULATED agents with hypothetical leverage, margins and depth: an illustration of a mechanism, never a prediction", "no strategic behaviour, no information, no recovery of prices"],
                         ["conservation of units and cash is checked exactly (to rounding error)", "the clearing mode is compared with the aggregate fixed-point solver (same rule, independent code)"])

    # ------------------------------------------------------------------------------------------------------------------------------ collateral
    COL_KEYS = {"kind", "values", "haircuts", "debt", "units", "haircut", "value", "penalty", "n_agents", "position", "margin", "depth", "shock", "margin_increase", "depth_factor", "adv", "sigma", "demands", "cash", "participation",
                "policy", "adv_haircut", "spread", "eta", "beta", "weights", "aum", "redemption"}

    def _run_collateral(self, body: dict) -> dict:
        _only(body, self.COL_KEYS, "/api/systemic/collateral")
        kind = _choice(body, "kind", ("state", "forced", "margin_call", "cashflow", "redemption"), "state")
        warn = ["haircuts, penalties and requirements are HYPOTHETICAL inputs unless taken from your lender's schedule"]
        if kind == "state":
            v = _vec(body, "values", 1, 500, nonneg=True)
            return self._env("systemic_collateral", {"view": "state", "result": fd.collateral_state(v, _vec(body, "haircuts", len(v), len(v), nonneg=True), _num(body, "debt", None, 0.0, 1e18))}, "user_file", warn, None)
        if kind == "margin_call":
            u, d, h = _num(body, "units", None, 1e-12, 1e18), _num(body, "debt", None, 0.0, 1e18), _num(body, "haircut", None, 0.0, 0.99)
            return self._env("systemic_margin_call", {"view": "margin_call", "result": {"call_price": fd.margin_call_price(u, d, h)}, "formula": "P* = D / ((1 - h) q); with a purchase on credit and a percent margin m, h = m"}, "user_file", warn, None)
        if kind == "forced":
            return self._env("systemic_forced_liquidation", {"view": "forced", "result": fd.forced_liquidation(_num(body, "value", None, 1e-12, 1e18), _num(body, "debt", None, 0.0, 1e18), _num(body, "haircut", None, 0.0, 1.0),
                                                                                                                  _num(body, "penalty", 0.05, 0.0, 1.0))}, "user_file", warn, ["s* = (D - (1 - h) V)/(h - penalty): feasible only if the haircut exceeds the penalty"])
        if kind == "redemption":
            w = _vec(body, "weights", 1, 100, nonneg=True)
            n = len(w)
            return self._env("systemic_redemption", {"view": "redemption", "result": fd.redemption_event(w, _num(body, "aum", None, 1.0, 1e15), _num(body, "redemption", 0.1, 1e-6, 0.99), _vec(body, "adv", n, n, positive=True), _vec(body, "sigma", n, n, nonneg=True),
                                                                                                     _choice(body, "policy", ("pro_rata", "correct_drift", "liquid"), "pro_rata"), _num(body, "cash", 0.0, 0.0, 1.0), _num(body, "participation", 0.1, 1e-3, 1.0))},
                             "user_file", warn, ["reuses src/cashflow/redemption.py and the liquidation cost model of src/algo/liquidation.py"])
        v = _vec(body, "values", 1, 200, nonneg=True)
        n = len(v)
        dem = _vec(body, "demands", 1, CAPS["demand_days"], nonneg=True)
        r = fd.cashflow_waterfall(v, _vec(body, "adv", n, n, positive=True), _vec(body, "sigma", n, n, nonneg=True), dem, _num(body, "cash", 0.0, 0.0, 1e18), _num(body, "participation", 0.1, 1e-3, 1.0),
                                  _choice(body, "policy", ("pro_rata", "liquid_first"), "pro_rata"), _num(body, "adv_haircut", 0.0, 0.0, 0.95), _scalar_or_list(body, "spread", n, 0.0004, 0.0, 1.0), _num(body, "eta", 0.142, 0.0, 10.0), _num(body, "beta", 0.6, 0.1, 2.0))
        return self._env("systemic_cashflow", {"view": "cashflow", "result": r}, "user_file", warn + ([] if r["survived"] else ["the fund CANNOT meet its payments under these assumptions: see the shortfall column"]),
                         ["accounting identities (demand = paid + shortfall, cash balance, assets conserved) are in result.identities"])

    # ------------------------------------------------------------------------------------------------------------------------------ scenario
    SC_KEYS = {"values", "evidence", "calibrate_from_platform", "include_engine", "tickers", "rows"}

    def _est_scenario(self, body: dict) -> float:
        _only(body, self.SC_KEYS, "/api/systemic/scenario")
        return 1.5 if body.get("include_engine", True) else 0.4

    def _run_scenario(self, body: dict) -> dict:
        _only(body, self.SC_KEYS, "/api/systemic/scenario")
        values, evidence = body.get("values", {}), body.get("evidence", {})
        if not isinstance(values, dict) or not isinstance(evidence, dict):
            raise ApiError("values and evidence must be objects")
        for k, ev in evidence.items():
            if not isinstance(ev, dict) or set(ev) - set(sc.EVIDENCE_KEYS) - {"note"}:
                raise ApiError(f"evidence for {k} is an object with {list(sc.EVIDENCE_KEYS)} (and optionally note)")
        values, evidence = dict(values), dict(evidence)
        calib = None
        if _bool(body, "calibrate_from_platform", False):
            frame = self._platform_returns()
            cols = [str(c) for c in frame.columns]
            tick = body.get("tickers", cols[:6])
            if not isinstance(tick, list) or not 2 <= len(tick) <= 12 or any(t not in cols for t in tick):
                raise ApiError(f"tickers must be 2 to 12 of the bundled tickers {cols}")
            sub = frame[tick].dropna().iloc[-_num(body, "rows", 750, 120, 5000, integer=True):]
            calib = sc.calibrate_returns(sub.to_numpy(), window_label=f"{sub.index[0].date()} to {sub.index[-1].date()} ({len(sub)} daily returns of {', '.join(tick)})")
            overridden = []
            for k in ("vol_daily", "correlation"):
                if k in values and not (isinstance(values[k], (int, float)) and not isinstance(values[k], bool) and abs(float(values[k]) - calib[k]) <= 1e-6 * max(abs(calib[k]), 1e-12)):
                    overridden.append(k)                                                                   # the user chose a different number: the platform's evidence is not evidence for it
                    continue
                values.setdefault(k, calib[k])
                evidence.setdefault(k, calib["evidence"][k])
        res = sc.run(values, evidence, _bool(body, "include_engine", True))
        if calib:
            res["calibration"] = {k: calib[k] for k in ("vol_daily", "correlation", "volatilities", "evidence")}
            res["calibration"]["overridden_by_user"] = overridden
            if overridden:
                res["caveats"] = list(res["caveats"]) + [f"{', '.join(overridden)}: you supplied a value different from the platform's estimate, so it stays HYPOTHETICAL (the platform's evidence is for its own estimate)"]
        return self._env("systemic_scenario", res, "simulated", [res["presentation"]["statement"], "the scenario cannot be presented as a forecast"], res["caveats"])
