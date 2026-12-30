"""Time-series research foundation endpoints (PHASE II Wave 4: P29.1.01-03, P29.2.05, P29.10.02), mounted on the Forecast tab.

``GET  /api/tsresearch/plan``         the protocol cards (``forecast.protocol.ProtocolSpec``) of every registered model and adapter, the baseline ladder, the causality-harness registry, the policy status
``POST /api/tsresearch/compare``      ``{dgp, n, phi, horizon, n_origins, methods, tier, seed}``: the fair benchmark protocol on a SIMULATED history, then the comparison report (DM-HLN, GW, MCS, Holm)
``POST /api/tsresearch/causality``    ``{model, seed, origin}``: the scramble-future harness on a simulated history (the negative control ``leaky_centred_smoother`` is offered and must FAIL)
``POST /api/tsresearch/diagnostics``  ``{dgp, n, seed}``: the time-series test battery (ADF, KPSS, PP, Ljung-Box, ARCH-LM, variance ratio) on a simulated series

Every reply says ``source: simulated`` and an ``evidence_class`` (simulation recovery, not empirical validation). Bodies are strict (unknown keys refused), sizes capped so a request answers in seconds; no
real data, no trial counter, nothing stored. No task-family benchmark policy is registered for time-series forecasting (docs/phase_ii/ts_forecast_policy_proposal.md): a formal run is never promotion-eligible.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from ..forecast import causality as cz
from ..forecast import evaluate as ev
from ..forecast import protocol as pr
from ..forecast.base import ForecastError, History
from ..research import ts_deep, ts_foundation       # noqa: F401  (register the deep-net and foundation-model adapters with the causality harness)
from ..research.ts_forecast import comparison_report, evaluate_fair
from ..forecast.registry import METHODS
from ..stats import timeseries as ts
from ..validation.dm_tests import InferenceError
from .api import ApiError
from .payload import clean
from .tsresearch_arima import ArimaRoutes
from .tsresearch_factor import FactorRoutes
from .tsresearch_statespace import StateSpaceRoutes
from .tsresearch_multi import MultivariateRoutes
from .typed import choice, items, num, only, whole

DGPS = ("random_walk", "ar1_returns", "garch", "regimes")
CANDIDATES = ("riskmetrics", "hull_white", "historical", "gbm", "garch", "har")           # cheap, registered methods; the rest are exercised offline
CAUSAL_MODELS = ("var", "bvar", "vecm", "dfm", "riskmetrics", "gbm", "har", "kalman", "arma", "leaky_centred_smoother")
MAX_N, MAX_ORIGINS, MAX_PATHS = 2600, 60, 300
EVIDENCE = "simulation recovery on a stated data-generating process (not empirical validation, not prospective)"
REFERENCES = [
    {"citation": "Diebold & Mariano (1995), J. Business & Economic Statistics 13(3):253-263", "label": "web-verified"},
    {"citation": "Hansen, Lunde & Nason (2011), Econometrica 79(2):453-497", "label": "web-verified"},
    {"citation": "Giacomini & White (2006), Econometrica 74(6):1545-1578", "label": "web-verified"},
    {"citation": "Gneiting & Raftery (2007), JASA 102(477):359-378 (proper scoring rules)", "label": "UNVERIFIED REFERENCE"},
]


@checked_counts(positive=('n',), whole=('n',))
def simulate(dgp: str, n: int, seed: int, phi: float = 0.0) -> History:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    if dgp == "random_walk":
        r = 0.01 * e
    elif dgp == "ar1_returns":
        r = np.zeros(n)
        for t in range(1, n):
            r[t] = phi * r[t - 1] + 0.01 * e[t]
    elif dgp == "garch":
        r, s2 = np.zeros(n), np.full(n, 1e-4)
        for t in range(1, n):
            s2[t] = 2e-6 + 0.08 * r[t - 1] ** 2 + 0.9 * s2[t - 1]
            r[t] = np.sqrt(s2[t]) * e[t]
    else:                                                                              # regimes
        s, r = 0, np.empty(n)
        u = rng.random(n)
        for t in range(n):
            r[t] = (0.005, 0.02)[s] * e[t]
            if u[t] > (0.98, 0.95)[s]:
                s = 1 - s
    idx = pd.bdate_range("2005-01-03", periods=n + 1)
    return History(100 * np.exp(np.r_[0.0, np.cumsum(r)]), idx)


class TsResearchApi(MultivariateRoutes, ArimaRoutes, StateSpaceRoutes, FactorRoutes):
    def __init__(self, app=None, ml=None):
        self.app = app

    def get_routes(self) -> dict:
        return {"/api/tsresearch/plan": self.plan}

    def post_routes(self) -> dict:
        return {"/api/tsresearch/compare": self.compare, "/api/tsresearch/causality": self.causality, "/api/tsresearch/diagnostics": self.diagnostics, **self.multi_post_routes(), **self.arima_post_routes(), **self.statespace_post_routes(), **self.factor_post_routes()}

    def plan(self, q: dict | None = None) -> dict:
        only(q or {}, set(), "/api/tsresearch/plan")
        cards = [pr.spec_of(m).as_dict() for m in METHODS.values()]
        for name, cls in pr.ADAPTERS.items():
            cards.append({"model_id": name, "input_history": "History plus a dated panel (rows after the origin are dropped)", "output_unit": "cumulative log return from the origin, (paths, steps)",
                          "output_kind": "samples", "min_history": cls.min_history, "information_set": "own history and panel dated <= as_of", "causal": True, "seeded": True,
                          "assumptions": cls.assumes, "evidence_class": "mechanism (no empirical claim)", "adapter": True})
        return clean({"protocol_cards": cards, "required_baselines": list(ev.REQUIRED_BASELINES), "extra_baselines": ["ridge_ar"], "seasonal_naive": "not applicable to daily returns", "candidates": list(CANDIDATES),
                      "dgps": list(DGPS), "causality_registered": sorted(cz.CAUSALITY_REGISTRY), "causality_unregistered": cz.uncovered(), "causality_models": list(CAUSAL_MODELS), "tiers": list(ev.TIERS),
                      "policy": {"registered": False, "note": "no task-family benchmark policy for time-series forecasting is registered; a formal run is never promotion-eligible (owner decision pending: docs/phase_ii/ts_forecast_policy_proposal.md)"},
                      "references": REFERENCES, "source": "platform", "evidence_class": EVIDENCE})

    def compare(self, body: dict) -> dict:
        only(body, {"dgp", "n", "phi", "horizon", "n_origins", "methods", "tier", "metric", "seed", "n_paths"}, "/api/tsresearch/compare")
        dgp = choice(body, "dgp", DGPS, "random_walk")
        n = whole(body, "n", 1600, 900, MAX_N)
        phi = num(body, "phi", 0.0, -0.9, 0.9)
        horizon = whole(body, "horizon", 5, 1, 21)
        n_origins = whole(body, "n_origins", 40, 25, MAX_ORIGINS)
        n_paths = whole(body, "n_paths", 200, 100, MAX_PATHS)
        tier = choice(body, "tier", ev.TIERS, "formal")
        metric = choice(body, "metric", ev.FAIR_METRICS, "crps")
        seed = whole(body, "seed", 0, 0, 2 ** 31 - 1)
        ms = body.get("methods", ["riskmetrics", "hull_white"])
        if not isinstance(ms, list) or not 1 <= len(ms) <= len(CANDIDATES) or any(m not in CANDIDATES for m in ms) or len(set(ms)) != len(ms):
            raise ApiError(f"methods must be 1 to {len(CANDIDATES)} distinct names from {list(CANDIDATES)}")
        h = simulate(dgp, n, seed, phi)
        try:
            fair = evaluate_fair(h, {m: METHODS[m] for m in ms}, horizon=horizon, n_origins=n_origins, step=10, n_paths=n_paths, seed=seed, tier=tier, primary_metric=metric,
                                    baselines=ev.default_baselines() if tier == "formal" else None)
            rep = comparison_report(fair, step=10, n_boot=199, seed=seed) if tier == "formal" else None
        except (ForecastError, InferenceError) as exc:
            raise ApiError(str(exc)) from None
        out = {k: fair[k] for k in ("models", "baselines", "candidates", "horizon", "origin_dates", "mean_loss", "mean_crps", "failures", "step", "overlapping_targets", "overlap_note", "fit_calls", "stale_state_reused", "tuning_budget", "identity", "status", "primary_metric", "seasonal_naive", "negative_results")}
        return clean({**out, "n_origins": len(fair["origins"]), "report": rep, "dgp": dgp, "source": "simulated", "evidence_class": EVIDENCE, "references": REFERENCES})

    def causality(self, body: dict) -> dict:
        only(body, {"model", "seed", "origin"}, "/api/tsresearch/causality")
        model = choice(body, "model", CAUSAL_MODELS, "var")
        seed = whole(body, "seed", 0, 0, 2 ** 31 - 1)
        pos = whole(body, "origin", 700, 650, 800)
        rng = np.random.default_rng(seed)
        n = 900
        idx = pd.bdate_range("2015-01-01", periods=n)
        r = rng.standard_normal((n, 3)) * 0.01
        h = History(100 * np.exp(np.cumsum(r[:, 0])), idx)
        levels = model == "vecm"
        panel = pd.DataFrame(np.cumsum(r[:, 1:], axis=1) if levels else r[:, 1:], index=idx, columns=["a", "b"])
        if model == "leaky_centred_smoother":
            fac, p = (lambda pan: cz.LeakyCentredSmoother(pan)), panel
        elif model in pr.ADAPTERS:
            fac, p = cz.CAUSALITY_REGISTRY[model], panel
        else:
            fac, p = cz.CAUSALITY_REGISTRY[model], None
        try:
            res = cz.check_causality(fac, h, pos, p, (1, 5), 40, seed)
        except ForecastError as exc:
            raise ApiError(str(exc)) from None
        res["expected"] = "FAIL (negative control: it reads the future)" if model == "leaky_centred_smoother" else "PASS"
        return clean({**res, "model": model, "negative_control": model == "leaky_centred_smoother", "source": "simulated", "evidence_class": "mechanism test on simulated data: a necessary condition for point-in-time validity, not a proof"})

    def diagnostics(self, body: dict) -> dict:
        only(body, {"dgp", "n", "seed", "phi"}, "/api/tsresearch/diagnostics")
        dgp = choice(body, "dgp", DGPS, "random_walk")
        n = whole(body, "n", 500, 100, 2000)
        seed = whole(body, "seed", 0, 0, 2 ** 31 - 1)
        phi = num(body, "phi", 0.0, -0.9, 0.9)
        h = simulate(dgp, n, seed, phi)
        lp, r = np.log(h.close), h.r
        rows = []
        for name, res in (("ADF on log price (H0 unit root)", ts.adf_test(lp, "c")), ("Phillips-Perron on log price (H0 unit root)", ts.phillips_perron(lp, "c")), ("KPSS on log price (H0 stationary)", ts.kpss_test(lp, "c"))):
            rows.append({"test": name, "statistic": res.statistic, "p_value": res.pvalue, "reject_5pct": res.reject()})
        lb, al, vr = ts.ljung_box(r, 10), ts.arch_lm(r, 5), ts.variance_ratio(h.close, 5)
        rows += [{"test": "Ljung-Box on returns (H0 no autocorrelation)", "statistic": lb["statistic"], "p_value": lb["pvalue"], "reject_5pct": lb["pvalue"] < 0.05},
                 {"test": "ARCH-LM on returns (H0 no ARCH)", "statistic": al["statistic"], "p_value": al["pvalue"], "reject_5pct": al["pvalue"] < 0.05},
                 {"test": "Variance ratio q=5, heteroskedasticity-robust (H0 random walk)", "statistic": vr["z_robust"], "p_value": vr["p_robust"], "reject_5pct": vr["p_robust"] < 0.05}]
        return clean({"dgp": dgp, "n": n, "tests": rows, "truth": {"random_walk": "unit root, no autocorrelation, no ARCH", "ar1_returns": "autocorrelated returns", "garch": "ARCH effects",
                                                                    "regimes": "volatility regimes (ARCH-like)"}[dgp], "source": "simulated", "evidence_class": EVIDENCE,
                      "note": "size and power of each test under stated DGPs are in tests/test_ts_econometrics_tests.py and docs/phase_ii/ts_econometrics_dossier.md"})
