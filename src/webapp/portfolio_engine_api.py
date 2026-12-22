"""Portfolio construction and investment decision engine endpoints (MASTER_SPEC section 18): ``src/portfolio/engine`` behind strictly validated JSON bodies.

``GET  /api/pfengine/catalog``      the S18 rows with what was reused and what is new, every analysis with its fields, limits, references with their verification status, limitations
``POST /api/pfengine/construct``    ``kind``: mean_variance, min_variance, max_sharpe, black_litterman, bayesian, hrp, herc, nco, risk_parity, robust, uncertainty_aware, cvar, cdar, maxdd, dro_cvar, distributional, regime, model_uncertainty
``POST /api/pfengine/constraints``  ``kind``: constrained (turnover, liquidity, borrow, leverage, margin, factor band, groups, costs), capacity
``POST /api/pfengine/dynamic``      ``kind``: multiperiod, risk_budget, drawdown_control
``POST /api/pfengine/analytics``    ``kind``: contributions, sensitivity, stress
``POST /api/pfengine/alpha``        ``kind``: combine
``POST /api/pfengine/validate``     ``kind``: walk_forward, audit, assets

Built on :mod:`alpha_ml_common` (declarative strict request schemas: booleans, strings, null and non-finite numbers are refused with a 400; unknown keys are refused; sizes are capped before anything is
allocated; a request the estimate puts above a few seconds runs as a background job and one above five minutes is refused with the estimate). Sources: ``simulated`` (a seeded world with a known truth),
``platform`` (the bundled daily ETF prices, HISTORICAL, train and validation segments only: the protected test and forward segments are never read), ``user_file`` (numbers typed into the request).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .alpha_ml_common import JOB_SECONDS, SYNC_SECONDS, LabRoutes, validate
from .api import ApiError
from .handoff import split as handoff_split
from .portfolio_engine_common import load, make_inputs
from .portfolio_engine_kinds import KINDS, precheck

LAB = "pfengine"
ROWS = [
    ("S18.0.01", "Mean-variance optimisation", "reuse + new", "engine.core.solve (one QP formulation, KKT certificate, shadow prices) checked against closed forms, scipy and the existing mean_variance.py / closed_form.py"),
    ("S18.0.02", "Black-Litterman", "reuse + new", "black_litterman.py reused; engine.methods.black_litterman adds typed views and the constrained optimisation; closed-form identities checked in the tests"),
    ("S18.0.03", "Bayesian allocation", "reuse + new", "bayesian.py posterior reused; the engine takes the mean of the constrained optima over posterior draws with the draws' spread"),
    ("S18.0.04", "Hierarchical Risk Parity", "reuse", "hierarchical.py reused; checked against an independent recursive implementation and closed forms; the book is checked against the engine's limits"),
    ("S18.0.05", "Nested Clustered Optimisation", "reuse + new", "nco.py reused; the block-diagonal exactness identity and the single-cluster limit are checked"),
    ("S18.0.06", "Risk parity", "reuse + new", "risk_parity.py reused; exact risk budgeting verified (equal contributions, budgets, convex-formulation optimality); the constrained variant reports its share error"),
    ("S18.0.07", "Robust optimisation", "new", "engine.robust: box + ellipsoid uncertainty for the mean, covariance inflation; worst-case return closed form with its adversary; MM iteration checked against an independent SOCP solve"),
    ("S18.0.08", "Distributionally robust allocation", "reuse + new", "robust_wasserstein.py reused; the same programme under every engine constraint (scenario.dro_cvar) agrees with it where both apply"),
    ("S18.0.09", "CVaR optimisation", "reuse + new", "cvar_optimize.py reused; scenario.cvar under every engine constraint agrees with it; LP value equals the recomputed empirical CVaR"),
    ("S18.0.10", "Drawdown-aware allocation", "reuse + new", "drawdown.py reused; scenario.cdar / maxdd under the engine constraints; regime.drawdown_scale exposure rule with its gap risk measured"),
    ("S18.0.11", "Uncertainty-aware portfolio construction", "new", "engine.robust.uncertainty_aware: standard-error box and estimation ellipsoid whose coverage is checked by simulation"),
    ("S18.0.12", "Distributional portfolio optimisation", "reuse + new", "engine.distributional: expected utility of scenarios by SQP with the exact Hessian under the constraints; agrees with distributional.portfolio.utility_book"),
    ("S18.0.13", "Regime-conditioned allocation", "new", "engine.regime: filtered HMM probabilities, regime moments, exact mixture moments; point-in-time test rewrites the future"),
    ("S18.0.14", "Multi-period portfolio optimisation", "new", "engine.multiperiod: LQ dynamic programme checked against the stacked normal equations and a hand-derived case; constrained joint QP; myopic comparison"),
    ("S18.0.15", "Transaction-cost-aware allocation", "reuse + new", "ml.allocation reused (square-root impact) for the capacity curve; engine objective with linear and quadratic costs: no-trade zone closed form checked"),
    ("S18.0.16", "Turnover constraints", "new", "L1 turnover rows with shadow price checked against finite differences; compared with ml.allocation where both apply"),
    ("S18.0.17", "Liquidity constraints", "new", "position-versus-volume and participation limits as rows; volumes from the bundled data or an assumption that is labelled"),
    ("S18.0.18", "Borrow constraints", "new", "short availability per name, total short book, borrow cost on the short book"),
    ("S18.0.19", "Leverage constraints", "reuse + new", "gross and net bands, margin budget; infeasible sets diagnosed by an elastic programme"),
    ("S18.0.20", "Factor exposure constraints", "new", "linear bands on loadings (market beta estimated on the window); a loading is a regression slope, not a causal exposure"),
    ("S18.0.21", "Capacity-aware allocation", "reuse + new", "AUM curve from ml.allocation's cost model; profit-maximising AUM; the impact coefficient is an assumption"),
    ("S18.0.22", "Dynamic risk budgets", "new", "regime-blended risk budgets solved exactly; volatility-target scaling; drawdown-based exposure rule"),
    ("S18.0.23", "Model uncertainty", "new", "average, maximin and minimax-regret across candidate estimators, solved through the saddle-point dual with a reported duality gap"),
    ("S18.0.24", "Alpha combination", "new", "engine.alpha: BLUE / inverse-variance combination of return forecasts, walk-forward with errors known at each date; Grinold scaling; calibration slope"),
    ("S18.0.25", "Marginal contribution to risk", "reuse + new", "risk.contributions reused as a cross-check; volatility and CVaR contributions with Euler identities checked by finite differences"),
    ("S18.0.26", "Marginal contribution to return", "new", "MCRet, marginal utility (what the optimiser equalises) and marginal Sharpe; the stationarity identity checked against the KKT multipliers"),
    ("S18.0.27", "Portfolio sensitivity analysis", "new", "exact derivative of the optimal weights from the KKT system, scaling grid, bootstrap dispersion, volatility/correlation stress"),
    ("S18.0.28", "Equities, FX, futures, options, crypto, rates and swaps where data and models exist", "partial", "exposure mapping on src/instruments with margin and lots; options first order; rates/swaps as par swaps priced by src.swaps on an assumed curve (Rates tab) or through a supplied PV01 (Instruments tab); no bundled data for FX, futures, options or swaps"),
    ("S18.0.29", "Feasibility, constraint satisfaction, solver status, numerical stability, out-of-sample performance", "new", "KKT certificates, infeasibility diagnosis, audit matrix, perturbation and scale-invariance checks, walk-forward comparison with HAC / bootstrap intervals and Holm adjustment"),
]
REFERENCES = {
    "rockafellar_uryasev_2000": {"ref": "Rockafellar, R. T. and Uryasev, S. Optimization of conditional value-at-risk, The Journal of Risk 2:21-42 (2000)", "status": "bibliographic record verified by web search (title, authors, volume, pages; the issue number differs between sources); paper text not read, the LP is implemented from the standard statement of the result and checked numerically"},
    "chekhlov_uryasev_zabarankin_2005": {"ref": "Chekhlov, A., Uryasev, S. and Zabarankin, M. Drawdown measure in portfolio optimization, International Journal of Theoretical and Applied Finance 8(1):13-58 (2005), doi 10.1142/S0219024905002767", "status": "bibliographic record and abstract verified by web search; text not read; the linear programme is written from the abstract's definitions and checked against brute-force search"},
    "mohajerin_esfahani_kuhn_2018": {"ref": "Mohajerin Esfahani, P. and Kuhn, D. Data-driven distributionally robust optimization using the Wasserstein metric: performance guarantees and tractable reformulations, Mathematical Programming 171(1-2):115-166 (2018), doi 10.1007/s10107-017-1172-1", "status": "record and abstract verified by web search; text not read; the worst-case CVaR formula used (empirical CVaR + eps ||w||/beta) is the one derived in src/portfolio/robust_wasserstein.py and checked by constructing the adversary"},
    "goldfarb_iyengar_2003": {"ref": "Goldfarb, D. and Iyengar, G. Robust portfolio selection problems, Mathematics of Operations Research 28(1):1-38 (2003), doi 10.1287/moor.28.1.1.14260", "status": "record and abstract verified by web search (uncertainty structures reformulated as second-order cone programmes); text not read; the support-function derivation is elementary and checked against the worst case found by sampling"},
    "spinu_2013": {"ref": "Spinu, F. An algorithm for computing risk parity weights, SSRN (2013), doi 10.2139/ssrn.2297383", "status": "record verified by web search through secondary sources (the convex formulation 1/2 x'Sigma x - b'log x); paper not read; used through the existing src/portfolio/risk_parity.py"},
    "garleanu_pedersen_2013": {"ref": "Garleanu, N. and Pedersen, L. H. Dynamic trading with predictable returns and transaction costs, Journal of Finance 68(6):2309-2340 (2013), doi 10.1111/jofi.12080", "status": "record and abstract verified by web search; text not read; the engine's finite-horizon linear-quadratic recursion is derived in the module docstring and is NOT their closed-form infinite-horizon solution"},
    "lopez_de_prado_2016": {"ref": "Lopez de Prado, M. Building diversified portfolios that outperform out of sample, Journal of Portfolio Management 42(4):59-69 (2016), doi 10.3905/jpm.2016.42.4.059", "status": "record verified by web search; text not read; HRP is used through the existing src/portfolio/hierarchical.py"},
    "lopez_de_prado_nco": {"ref": "Lopez de Prado, M. A robust estimator of the efficient frontier, SSRN 3469961 (posted 2019)", "status": "record verified by web search; text not read; NCO is used through the existing src/portfolio/nco.py"},
    "jorion_1986": {"ref": "Jorion, P. Bayes-Stein estimation for portfolio analysis, Journal of Financial and Quantitative Analysis 21(3):279-292 (1986), doi 10.2307/2331042", "status": "record verified by web search; text not read; used through src/portfolio/bayesian.py"},
    "black_litterman_1992": {"ref": "Black, F. and Litterman, R. Global portfolio optimization, Financial Analysts Journal 48(5):28-43 (1992), doi 10.2469/faj.v48.n5.28", "status": "record and abstract verified by web search; text not read; used through src/portfolio/black_litterman.py"},
    "grinold_kahn": {"ref": "Grinold, R. C. and Kahn, R. N. Active Portfolio Management, 2nd ed. (2000)", "status": "already in RESEARCH_REGISTRY through the Alpha Lab; the scaling mu = IC sigma z is used as stated there; not re-verified here"},
}
LIMITATIONS = [
    "A passing test shows the optimiser solves the stated problem; it says nothing about whether the problem is worth solving. Optimised portfolios rarely beat 1/N out of sample on a small universe with an estimated mean: the walk-forward tab reports what it measures, with Holm adjustment across the family, and no alpha is claimed anywhere.",
    "Platform results are HISTORICAL, on 15 bundled ETFs, train and validation segments only. Every out-of-sample figure there is a look at development data; the protected test and forward segments are not read and no final holdout is evaluated here.",
    "Simulated results show recovery of a known structure (estimation loss against the oracle), not performance on markets.",
    "Shadow prices are unique only when the active constraints are linearly independent; duplicated binding limits (net exposure and gross leverage of a long-only book) split a multiplier between them.",
    "Heuristic allocators (hierarchical, nested clustering, risk parity) ignore the position and group limits: their books are checked and breaches reported, not repaired. Constrained risk parity has no exact solution and reports its share error.",
    "The robust covariance box holds for long-only books only and is a relaxation (the worst matrix need not be positive semi-definite); the ellipsoid and box sets describe sampling error under i.i.d. normality, which returns do not satisfy.",
    "Regime-conditioned moments rest on a hidden-Markov filter fitted to the equal-weighted market of the window; the regime-return link is an association, regime means are the least reliable inputs and are off by default.",
    "The multi-period solver plans on a GIVEN forecast path; its advantage over myopic trading is model-based and is measured on simulated worlds only. The Garleanu-Pedersen infinite-horizon closed form is not implemented.",
    "Capacity rests on an assumed impact coefficient and, off the platform, assumed volumes: a hypothetical figure that moves with the square of those assumptions.",
    "Options enter as delta-equivalent exposures (gamma, vega, theta are not in the risk); rates and swaps: the Rates tab prices par swaps (PV01 by full repricing, src.swaps) on an ASSUMED zero curve and yield-change covariance that you set, the Instruments tab takes a supplied PV01; the platform holds no FX, futures, options or swap series; inverse (coin-margined) contracts are refused.",
    "Factor-exposure bands use the market beta estimated on the window (a regression slope, an association); Fama-French factor loadings are not wired in this version.",
    "Distributional optimisation uses Student-t margins with a Gaussian copula or historical scenarios: descriptions of the sample, not density forecasts (the walk-forward density forecasts of src/distributional are the forecast route).",
]
LIMITS = {"assets": 30, "rows": 3000, "scenarios": 2500, "drawdown_scenarios": 1000, "periods": 30, "walk_forward_methods": 8, "walk_forward_dates": 120}


class Routes(LabRoutes):
    def _handoff_context(self, handoff: dict, tab: str, kid: str, params: dict) -> dict:
        """What this receiver can verify of a hand-off's ``expect``: the asset order and set of the book it will use, its currency (the bundled ETFs are quoted in USD, simulated and typed returns have no currency),
        the window's last day and a hash of the window's returns."""
        if "n_factors" not in params:
            return {}
        ctx = load(self.app, params)
        R = ctx.returns
        key = f"{ctx.source}:{list(R.columns)}:{len(R)}"
        return {"assets": list(R.columns), "currency": "USD" if ctx.source == "platform" else "", "dataset_key": key, "content_hash": hashlib.sha256(np.ascontiguousarray(R.to_numpy(dtype=float)).tobytes()).hexdigest()[:16],
                "observed_through": R.index[-1] if isinstance(R.index, pd.DatetimeIndex) else None, "model_version": f"{params.get('density_model', '')}" if kid == "distributional" and params.get("scenarios") == "density_forecast" else ""}   # only a density model that RAN has a version

    """:class:`LabRoutes` with a synchronous ``precheck`` before a request is submitted as a job: an invalid setting of a job-sized request (an unknown ticker, a malformed view, a minimum weight above the maximum)
    is refused with a 400 at submission instead of failing inside the job."""

    def _route(self, tab: str):
        def route(body):
            try:
                if not isinstance(body, dict):
                    raise ApiError(f"/api/{self.lab}/{tab} takes a JSON object")
                kid = body.get("kind")
                if isinstance(kid, bool) or not isinstance(kid, str) or kid not in self.index[tab]:
                    raise ApiError(f"kind must be one of {list(self.index[tab])}")
                kind = self.index[tab][kid]
                body, handoff = handoff_split(body)                                         # an optional hand-off record is checked against the table by this API, not only by the page
                params = validate(kind, body)
                seconds = float(kind.est(params)) if kind.est else 0.5
                if seconds > JOB_SECONDS:
                    raise ApiError(f"that request would take about {seconds:.0f} s (limit {JOB_SECONDS:.0f} s): reduce the sizes, the methods or the decision dates")
                precheck(self.app, kid, params)
                record = self._check_handoff(handoff, tab, kid, params, body)
                if seconds <= SYNC_SECONDS:
                    return self._reply(tab, kind, params, record)
                return self.app.submit_task(f"{self.lab}: {kid} (~{seconds:.0f} s)", lambda progress: self._reply(tab, kind, params, record))
            except ApiError:
                raise
            except (ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError, MemoryError, FloatingPointError, ImportError, IndexError) as error:
                raise ApiError(str(error)) from None
        return route


class PortfolioEngineApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml
        self.routes = Routes(app, LAB, "Portfolio construction and decision engine", KINDS(), ROWS, REFERENCES, LIMITATIONS, LIMITS)

    def get_routes(self) -> dict:
        return self.routes.get_routes()

    def post_routes(self) -> dict:
        return self.routes.post_routes()
