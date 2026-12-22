"""The Distributional Forecasting endpoints (MASTER_SPEC section 10): scoring and calibration of predictive distributions, quantile / density / neural / Bayesian models against a known truth, walk-forward
evaluation on return series, conformal prediction, ensembles and uncertainty, tails, joint and multivariate forecasts, distributional portfolio decisions and the point-in-time audit.

``GET  /api/distribution/catalog``      models, scores, sources, caps, references (verified or not), what is simulated and what is not
``POST /api/distribution/score``        proper scores, PIT / coverage / Mincer-Zarnowitz diagnostics of a forecast (simulated truth with a deliberately wrong version, or your own y, mu, sigma)
``POST /api/distribution/propriety``    Monte Carlo expected score of Gaussian forecasts of different scale under a known truth: the minimiser of a proper rule is the true scale
``POST /api/distribution/worlds``       fit models on a SIMULATED conditional distribution (known truth) and score them out of sample against the oracle
``POST /api/distribution/walkforward``  point-in-time walk-forward of the models on a return series (simulated GARCH, platform ETF returns or yours): scores, calibration, sequential evidence vs the baseline
``POST /api/distribution/conformal``    online split / weighted / adaptive conformal intervals on a series (simulated variance shift or yours), coverage and the ACI bound
``POST /api/distribution/ensemble``     linear pool vs quantile average vs beta-transformed pool (simulated, known truth); aleatoric / epistemic decomposition of a neural ensemble (simulated, known noise)
``POST /api/distribution/tail``         extreme-quantile forecasts by extreme value theory against the Gaussian and the empirical quantile (simulated truth or return series)
``POST /api/distribution/joint``        joint return-volatility walk-forward (simulated GJR world with known truth, or a return series)
``POST /api/distribution/multivariate`` multivariate Gaussian / Student t walk-forward with energy, variogram and log scores
``POST /api/distribution/bayes``        Bayesian predictive distribution: simulation-based calibration, posterior-predictive checks, variance decomposition
``POST /api/distribution/portfolio``    decisions from forecast distributions: the simulated-truth study of point forecast vs distribution, or the books for margins you give
``POST /api/distribution/audit``        the point-in-time audit: rewrite the future, require unchanged forecasts
``POST /api/distribution/evidence``     anytime-valid comparison of two score series

**Sources** (echoed with a label): ``simulated`` (known truth, SYNTHETIC), ``platform`` (the bundled daily prices: HISTORICAL), ``user`` (numbers you paste). Nothing reads a saved ML experiment: the protected
test and forward segments and the NVDA/MU holdout are never touched. Results are prediction and association, never causation; no result is a claim of alpha. Sizes are capped; a request that would take
more than a few seconds runs as a background job and is polled at ``/api/job/<id>``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as st

from ..assets import common
from ..distributional import conformal as cf
from ..distributional import density as dn
from ..distributional import ensemble as en
from ..distributional import evidence as evd
from ..distributional import joint as jt
from ..distributional import netportfolio as npf
from ..distributional import multivariate as mv
from ..distributional import pipeline as pl
from ..benchmarks import policy as pol
from ..benchmarks import runners as bench_runners
from ..distributional import portfolio as pf
from ..distributional import report as rp
from ..distributional import scoring as sc
from ..distributional import sim, tail as tl
from ..distributional.predictive import MixtureNormal, Normal, StudentT
from .api import ApiError
from .typed import choice as _choice
from .typed import num_optional as _num
from .typed import only as _only
from .typed import boolean as _bool
from .payload import clean

SYNC_SECONDS, JOB_SECONDS = 6.0, 240.0
MAX_VECTOR = 20000
ROUTES = ("score", "propriety", "worlds", "walkforward", "conformal", "ensemble", "tail", "joint", "multivariate", "bayes", "portfolio", "audit", "evidence")
SOURCES = ("simulated", "platform", "user")
REFERENCES = {
    "gneiting_raftery_2007": {"ref": "Gneiting and Raftery (2007) Strictly proper scoring rules, prediction, and estimation, JASA 102(477):359-378", "status": "see RESEARCH_REGISTRY.md (verified entries marked there)"},
    "ferro_2014": {"ref": "Ferro (2014) Fair scores for ensemble forecasts, QJRMS 140(683):1917-1923", "status": "see RESEARCH_REGISTRY.md"},
    "gibbs_candes_2021": {"ref": "Gibbs and Candes (2021) Adaptive conformal inference under distribution shift, NeurIPS 34", "status": "see RESEARCH_REGISTRY.md"},
    "romano_2019": {"ref": "Romano, Patterson and Candes (2019) Conformalized quantile regression, NeurIPS 32", "status": "see RESEARCH_REGISTRY.md"},
    "mcneil_frey_2000": {"ref": "McNeil and Frey (2000) Estimation of tail-related risk measures for heteroscedastic financial time series, Journal of Empirical Finance 7(3-4):271-300", "status": "see RESEARCH_REGISTRY.md"},
}


def _vec(body: dict, key: str, lo: int = 20, hi: int = MAX_VECTOR, required: bool = True):
    """A list of finite numbers (no booleans, strings or nulls)."""
    raw = body.get(key)
    if raw is None:
        if required:
            raise ApiError(f"{key} is required: a list of {lo} to {hi} numbers")
        return None
    if not isinstance(raw, list) or not lo <= len(raw) <= hi:
        raise ApiError(f"{key} must be a list of {lo} to {hi} numbers")
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ApiError(f"{key} must contain only finite numbers (no booleans, strings, nulls, NaN or infinity)")
    return np.asarray(raw, dtype=float)


def _names(body: dict, key: str, options, default) -> list:
    raw = body.get(key, default)
    if not isinstance(raw, list) or not raw or not all(isinstance(m, str) and m in options for m in raw) or len(set(raw)) != len(raw):        # types first: set() of a list entry would raise TypeError
        raise ApiError(f"{key} must be a non-empty list of distinct names from {list(options)}")
    return list(raw)


def _nlist(body: dict, key: str, default: int) -> int:
    """The length of a list-valued setting for the cost estimate, without trusting its type (the run validates it for real)."""
    v = body.get(key)
    return len(v) if isinstance(v, list) and v else default


def _matrix(body: dict, key: str, rows=(40, 6000), cols=(2, 15)) -> np.ndarray:
    raw = body.get(key)
    if not isinstance(raw, list) or not rows[0] <= len(raw) <= rows[1] or not all(isinstance(r, list) and cols[0] <= len(r) <= cols[1] for r in raw) or len({len(r) for r in raw}) != 1:
        raise ApiError(f"{key} must be a rectangular list of {rows[0]} to {rows[1]} rows of {cols[0]} to {cols[1]} numbers")
    for r in raw:
        for v in r:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ApiError(f"{key} must contain only finite numbers")
    return np.asarray(raw, dtype=float)


class DistributionalApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/distribution/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {f"/api/distribution/{n}": self._route(n) for n in ROUTES}

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ cost and jobs
    def _route(self, name: str):
        run, est = getattr(self, "_run_" + name), getattr(self, "_est_" + name)

        def route(body):
            _only(body, ALLOWED[name], f"/api/distribution/{name}")
            self._no_stray_data(name, body)
            try:
                self._policy(name, body)                                                             # benchmark policy dist.mdn_pnn (owner decision 1): a neural model needs its benchmark, or the explicit exploratory mode
                seconds = est(body)
                return self._go(name, seconds, lambda progress: self._stamp(name, body, self._safe(run, body)))
            except (ValueError, np.linalg.LinAlgError, OverflowError, ZeroDivisionError, MemoryError) as e:
                raise ApiError(str(e)) from None
        return route

    NEURAL = ("mdn", "pnn_normal", "pnn_t")

    @classmethod
    def _neural_requested(cls, name: str, body: dict) -> list:
        """The neural distributional models a request trains (MixtureDensityNetwork, ProbabilisticNN): the ``models`` of the pipeline routes, or the ensemble route's 'uncertainty' kind (a ProbabilisticNN bootstrap ensemble)."""
        if name == "ensemble":
            return ["pnn_normal"] if body.get("kind") == "uncertainty" else []
        models = body.get("models")
        return [m for m in models if m in cls.NEURAL] if name in ("walkforward", "audit", "worlds") and isinstance(models, list) else []

    def _policy(self, name: str, body: dict) -> None:
        """Tier gate. ``formal`` (default): only the walk-forward route can benchmark a neural model (it runs the candidate and the policy's baselines inline on one partition); every other variant that trains one is
        refused with the way forward. ``exploratory``: explicit opt-in, the response is labelled unvalidated. A request without a neural model is untouched (a bad ``research_mode`` is still an error)."""
        try:
            mode = pol.research_mode(body)
            if not self._neural_requested(name, body):
                return
            route = f"/api/distribution/{name}"
            if mode == "formal" and name != "walkforward":
                pol.log_event(self.app.root, "dist.mdn_pnn", "formal", "refused", route, "no formal runner for this variant")
                raise ValueError(f"a neural distributional model on /api/distribution/{name} has no formal benchmark runner (policy dist.mdn_pnn benchmarks it on /api/distribution/walkforward against the constant normal, constant Student t, "
                                 "historical and volatility-scaled normal baselines). Run the walk-forward benchmark, or pass research_mode 'exploratory' for an explicitly UNVALIDATED run")
            pol.gate_inline(self.app.root, "dist.mdn_pnn", body, route)
        except ValueError as exc:
            raise ApiError(str(exc)) from None

    def _stamp(self, name: str, body: dict, result):
        if self._neural_requested(name, body) and pol.research_mode(body) == "exploratory":
            return pol.stamp(result, pol.exploratory_status("dist.mdn_pnn"))
        return result

    @staticmethod
    def _no_stray_data(name: str, body: dict) -> None:
        """Data you supply must be used: a request that carries your numbers (or a ticker) while its ``source`` says otherwise is refused rather than answered from simulated data."""
        if "source" not in ALLOWED[name]:
            return
        src = body.get("source", "simulated")
        if not isinstance(src, str):
            return                                                                                  # the source check itself reports it
        if src != "user":
            stray = [k for k in ("returns", "y", "mu", "sigma", "mid") if k in body and k in ALLOWED[name]]
            if stray:
                raise ApiError(f"{stray[0]} is data of yours, but source is {src!r}: set source to 'user' to use it (it would otherwise be ignored and a simulated series used)")
        if src != "platform":
            stray = [k for k in ("ticker", "tickers", "rows") if k in body and k in ALLOWED[name]]
            if stray:
                raise ApiError(f"{stray[0]} applies to source 'platform' only, but source is {src!r}: it would be ignored")

    @staticmethod
    def _safe(run, body):
        try:
            return run(body)
        except ApiError:
            raise
        except (ValueError, np.linalg.LinAlgError, OverflowError, ZeroDivisionError) as e:
            raise ApiError(str(e)) from None

    def _go(self, name: str, seconds: float, work):
        """Answer now when the estimated time is at most ``SYNC_SECONDS``, as a background job up to ``JOB_SECONDS``, else refuse before computing anything."""
        if seconds > JOB_SECONDS:
            raise ApiError(f"that request would take about {seconds:.0f} s (limit {JOB_SECONDS:.0f} s): use fewer rows, models, origins or replications")
        if seconds <= SYNC_SECONDS:
            return work(lambda text: None)
        return self.app.submit_task(f"distribution: {name} (~{seconds:.0f} s)", work)

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ data
    def _returns(self, body: dict, default_n: int = 2400) -> tuple:
        """(returns, part, description, oracle or None, as_of)."""
        src = _choice(body, "source", SOURCES, "simulated")
        if src == "simulated":
            n = _num(body, "n_obs", default_n, 600, pl.MAX_ROWS, integer=True)
            nu = _num(body, "nu", 6.0, 2.5, 60.0)
            seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
            w = sim.ar_garch_returns(n, seed=seed, nu=nu)
            return w["returns"], "simulated", w["label"], w["oracle"], None
        if src == "platform":
            bundle = self.app.builder.default_bundle()
            tickers = list(bundle.prices.columns)
            t = body.get("ticker", tickers[0])
            if not isinstance(t, str) or t not in tickers:
                raise ApiError(f"ticker must be one of {tickers}")
            rows = _num(body, "rows", 2400, 600, pl.MAX_ROWS, integer=True)
            px = bundle.prices[t].dropna().astype(float)
            r = np.log(px).diff().dropna().to_numpy()[-rows:]
            if len(r) < 600:
                raise ApiError(f"{t} has only {len(r)} daily returns; at least 600 are needed")
            return r, "platform", f"HISTORICAL: daily log returns of {t} from the platform's bundled prices ({len(r)} days to {px.index[-1].date()})", None, px.index[-1]
        r = _vec(body, "returns", 600, pl.MAX_ROWS)
        return r, "user_file", f"your {len(r)} returns (taken as daily log returns)", None, None

    def _check_source(self, body: dict) -> None:
        """Cheap validation of the data source BEFORE the cost estimate, so that a bad ticker or a malformed list is a 400 at once and not an error inside a background job."""
        src = _choice(body, "source", SOURCES, "simulated")
        if src == "platform":
            tickers = list(self.app.builder.default_bundle().prices.columns)
            t = body.get("ticker", tickers[0])
            if not isinstance(t, str) or t not in tickers:
                raise ApiError(f"ticker must be one of {tickers}")
        elif src == "user":
            _vec(body, "returns", 600, pl.MAX_ROWS)

    @staticmethod
    def _env(kind: str, data: dict, part: str, notes=None, warnings=None, as_of=None) -> dict:
        body = dict(data)
        for reserved in ("notes", "warnings", "source", "sources", "kind", "as_of"):
            if reserved in body:
                body[f"method_{reserved}"] = body.pop(reserved)
        body["data_kind"] = {"simulated": "synthetic", "platform": "historical", "user_file": "user-supplied"}[part]
        return clean(common.envelope(kind, body, {"distribution": part}, warnings or [], as_of, notes or []))

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ catalog
    def catalog(self, query=None) -> dict:
        models = [
            {"id": "linear_qr", "label": "Linear quantile regression (exact LP, crossing repaired by sorting)", "row": "S10.0.01", "output": "quantiles", "has_density": False},
            {"id": "quantile_gbm", "label": "Quantile gradient boosting (scikit-learn / LightGBM)", "row": "S10.0.02", "output": "quantiles", "has_density": False},
            {"id": "dboost_normal", "label": "Distributional boosting, normal (own natural-gradient implementation; NGBoost not installed)", "row": "S10.0.03", "output": "normal", "has_density": True},
            {"id": "dboost_t", "label": "Distributional boosting, Student t (nu fixed at 5)", "row": "S10.0.03", "output": "student_t", "has_density": True},
            {"id": "mdn", "label": "Mixture density network (2 components)", "row": "S10.0.04", "output": "normal mixture", "has_density": True},
            {"id": "pnn_normal", "label": "Probabilistic neural network, normal head", "row": "S10.0.05", "output": "normal", "has_density": True},
            {"id": "pnn_t", "label": "Probabilistic neural network, Student t head (nu learned)", "row": "S10.0.05", "output": "student_t", "has_density": True},
            {"id": "bayes_linear", "label": "Bayesian linear regression (conjugate; Student t posterior predictive)", "row": "S10.0.06", "output": "student_t", "has_density": True},
            {"id": "cde_kde", "label": "Conditional kernel density (nearest-neighbour Nadaraya-Watson)", "row": "S10.0.09", "output": "normal mixture", "has_density": True},
            {"id": "constant_normal", "label": "Baseline: unconditional normal", "row": "-", "output": "normal", "has_density": True},
            {"id": "historical", "label": "Baseline: historical (empirical quantiles)", "row": "-", "output": "quantiles", "has_density": False},
            {"id": "vol_scaled_normal", "label": "Baseline: normal scaled by the 21-day volatility (the benchmark every model is compared with)", "row": "-", "output": "normal", "has_density": True}]
        return clean({"models": models, "worlds": [{"id": w, "description": sim.DESCRIPTIONS[w]} for w in sim.WORLDS], "walkforward_models": list(pl.MODELS), "world_models": list(pl.WORLD_MODELS), "sources": list(SOURCES),
                      "scores": ["crps", "log_score", "pinball", "interval_score", "energy_score", "variogram_score", "tw_crps"],
                      "limits": {"rows": pl.MAX_ROWS, "vector": MAX_VECTOR, "sync_seconds": SYNC_SECONDS, "job_seconds": JOB_SECONDS, "assets": pf.MAX_ASSETS, "scenarios": pf.MAX_SCENARIOS},
                      "conformal_methods": list(cf.METHODS), "conformal_scores": list(cf.SCORE_TYPES), "references": REFERENCES,
                      "notes": ["Every simulated result is SYNTHETIC: it shows how a method behaves when its assumptions hold, not that it works on markets.",
                                "Scores are proper: in expectation the true distribution scores best. A model that scores well on a historical series has predicted it; that is prediction, not causation, and not evidence of alpha.",
                                "Quantile-only models have no density: they cannot be scored by the log score, and their CRPS is approximated from their levels.",
                                "The protected test and forward segments of ML experiments and the NVDA/MU holdout are never read here."]})

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ score
    def _est_score(self, body):
        n = _num(body, "n", 1500, 100, 5000, integer=True) if body.get("source", "simulated") == "simulated" else 1.0
        return 0.3 + 3e-4 * n

    def _run_score(self, body):
        src = _choice(body, "source", ("simulated", "user"), "simulated")
        stride, lag = _num(body, "stride", 1, 1, 250, integer=True), _num(body, "lag", 0, 0, 250, integer=True)
        if src == "simulated":
            world = _choice(body, "world", sim.WORLDS, "hetero")
            n = _num(body, "n", 1500, 100, 5000, integer=True)
            seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
            forecast = _choice(body, "forecast", ("oracle", "too_narrow", "too_wide", "biased", "unconditional_normal"), "oracle")
            w = sim.simulate(world, n, seed=seed)
            pred = Normal(np.full(n, w["y"].mean()), np.full(n, w["y"].std())) if forecast == "unconditional_normal" else rp.distort(w["oracle"], forecast)
            sb = rp.predictive_scoreboard(pred, w["y"], stride, lag)
            oracle = rp.predictive_scoreboard(w["oracle"], w["y"], stride, lag)
            desc = f"{w['label']}; forecast: {forecast}"
            out = {"scoreboard": sb, "oracle": {"crps": oracle["crps"], "log_score": oracle["log_score"]}, "forecast": forecast, "world": world, "truth_known": True,
                   "pit_values": sb["per_forecast"]["pit"][:2000], "reading": self._reading(sb)}
            part = "simulated"
        else:
            y, mu, sigma = _vec(body, "y"), _vec(body, "mu"), _vec(body, "sigma")
            if not (len(y) == len(mu) == len(sigma)):
                raise ApiError("y, mu and sigma must have the same length")
            if np.any(sigma <= 0):
                raise ApiError("sigma must be positive")
            family = _choice(body, "family", ("normal", "student_t"), "normal")
            if family == "student_t":
                nu = _num(body, "nu", 5.0, 2.1, 200.0)
                pred = StudentT(mu, sigma, nu)
            else:
                pred = Normal(mu, sigma)
            sb = rp.predictive_scoreboard(pred, y, stride, lag)
            desc = f"your {len(y)} outcomes against the {family} forecasts you gave"
            out = {"scoreboard": sb, "truth_known": False, "pit_values": sb["per_forecast"]["pit"][:2000], "reading": self._reading(sb)}
            part = "user_file"
        out["scoreboard"] = {k: v for k, v in out["scoreboard"].items() if k != "per_forecast"}
        out["source_description"] = desc
        return self._env("distribution_score", out, part, ["Lower scores are better. PIT and coverage tests assume independent forecasts: set stride to the horizon for overlapping forecasts."])

    @staticmethod
    def _reading(sb: dict) -> list:
        out = [f"PIT: {sb['pit']['shape']['reading']}"]
        c90 = sb["coverage"]["0.9"]
        out.append(f"90% interval covered {100 * c90['coverage']:.1f}% of outcomes (95% interval {100 * c90['coverage_interval'][0]:.1f} to {100 * c90['coverage_interval'][1]:.1f}%)")
        if "kupiec" in c90:
            out.append(f"Kupiec p = {c90['kupiec']['p_value']:.3g}; Christoffersen independence p = {c90['christoffersen']['p_value']:.3g}")
        mz = sb.get("mincer_zarnowitz_mean")
        if mz and "slope" in mz:
            out.append(f"Mincer-Zarnowitz slope of the outcome on the forecast mean: {mz['slope']:.2f} (1 = calibrated, below 1 = over-confident about the mean)")
        return out

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ propriety
    def _est_propriety(self, body):
        return 0.1 + 1.5e-6 * _num(body, "n", 40000, 2000, 200000, integer=True) * 33

    def _run_propriety(self, body):
        score = _choice(body, "score", ("crps", "log", "pinball05", "interval90", "squared_error_of_sigma"), "crps")
        truth = _choice(body, "truth", ("normal", "student_t"), "normal")
        r = sc.propriety_curve(score, truth, None, _num(body, "n", 40000, 2000, 200000, integer=True), _num(body, "seed", 0, 0, 10 ** 6, integer=True), _num(body, "nu", 5.0, 2.5, 60.0))
        r["proper"] = score != "squared_error_of_sigma"
        r["reading"] = (f"expected {score} score of N(0, s^2) forecasts when the outcome is truly {truth} with unit variance; minimised at s = {r['argmin']:.3f} (truth 1)"
                        + ("" if r["proper"] else ": an IMPROPER rule: its minimiser is not the truth, so a forecaster is rewarded for misreporting"))
        return self._env("distribution_propriety", r, "simulated", ["SIMULATED: the minimiser of a proper score is the true scale; the grid resolution is 0.05."])

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ worlds
    def _est_worlds(self, body):
        models = _names(body, "models", pl.WORLD_MODELS, ["constant_normal", "linear_qr", "dboost_normal", "bayes_linear"])
        _choice(body, "world", sim.WORLDS, "hetero")
        n = _num(body, "n_train", 2000, 200, 6000, integer=True)
        _num(body, "n_test", 2000, 200, 6000, integer=True)
        _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        return 0.5 + sum(pl.SECONDS_PER_FIT[m] * max(n, 500) / 1500.0 for m in models)

    def _run_worlds(self, body):
        models = _names(body, "models", pl.WORLD_MODELS, ["constant_normal", "linear_qr", "dboost_normal", "bayes_linear"])
        r = pl.evaluate_world(_choice(body, "world", sim.WORLDS, "hetero"), _num(body, "n_train", 2000, 200, 6000, integer=True), _num(body, "n_test", 2000, 200, 6000, integer=True), models, _num(body, "seed", 0, 0, 10 ** 6, integer=True))
        r["source_description"] = r["label"]
        notes = ["The oracle is the TRUE conditional distribution: no model can beat it in expectation. 'crps_excess_over_oracle' is each model's estimation and misspecification cost.",
                 "linear_qr and quantile_gbm are scored by the CRPS approximated from their quantile levels and compared with the oracle's CRPS computed the same way."]
        if r["world"] == "noise":
            notes.append("NULL WORLD: the features carry no information; a model that scores below the unconditional normal here is fitting noise.")
        return self._env("distribution_worlds", r, "simulated", notes)

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ walk-forward
    def _wf_args(self, body: dict) -> dict:
        horizon = _num(body, "horizon", 5, 1, 63, integer=True)
        models = _names(body, "models", pl.MODELS, ["constant_normal", "vol_scaled_normal", "linear_qr", "dboost_normal", "bayes_linear"])
        if any(m in self.NEURAL for m in models) and pol.research_mode(body) == "formal":                    # the benchmark runs INLINE: the policy's required baselines join the same walk-forward (same origins, features, refits)
            models = list(dict.fromkeys(list(pol.get("dist.mdn_pnn").baselines_required) + models))
        return {"horizon": horizon, "models": models, "min_train": _num(body, "min_train", 750, 250, 4000, integer=True),
                "refit_every": _num(body, "refit_every", 25, 1, 500, integer=True), "stride": _num(body, "stride", None, 1, 250, integer=True), "seed": _num(body, "seed", 0, 0, 10 ** 6, integer=True)}

    def _est_walkforward(self, body):
        self._check_source(body)
        a = self._wf_args(body)
        n = {"simulated": _num(body, "n_obs", 2400, 600, pl.MAX_ROWS, integer=True), "platform": _num(body, "rows", 2400, 600, pl.MAX_ROWS, integer=True), "user": _nlist(body, "returns", 1000)}[_choice(body, "source", SOURCES, "simulated")]
        _num(body, "nu", 6.0, 2.5, 60.0)
        _num(body, "bound", None, 1e-9, 10.0)
        _bool(body, "evidence", True)
        stride = a["stride"] or a["horizon"]
        models = list(dict.fromkeys(a["models"] + ([pl.BASELINE] if pl.BASELINE not in a["models"] else [])))
        return pl.estimate_seconds(models, n, a["horizon"], stride, a["refit_every"], a["min_train"]) + 0.2

    def _run_walkforward(self, body):
        r, part, desc, oracle, as_of = self._returns(body)
        a = self._wf_args(body)
        if oracle is not None and a["horizon"] != 1:
            oracle = None                                                                                  # the oracle one-step law is not the h-step law
        res = pl.walk_forward(r, oracle=oracle, **a)
        out = {k: v for k, v in res.items() if k not in ("summaries", "per_origin_log")}
        out["source_description"] = desc
        out["oracle_available"] = oracle is not None
        if _bool(body, "evidence", True):
            bound = _num(body, "bound", None, 1e-9, 10.0)
            declared = bound if bound is not None else float(3.0 * np.std(r[: a["min_train"]]) * math.sqrt(a["horizon"]))
            rule = "declared by you" if bound is not None else "3 x the standard deviation of the first training window's returns x sqrt(horizon): fixed before the first forecast"
            ev = {}
            stride = res["stride"]
            for m, c in res["per_origin_cmp"].items():
                if m == pl.BASELINE:
                    continue
                e = evd.compare_scores(np.array(c["score"]), np.array(c["baseline"]), bound=declared, stride=1, lag=max(0, math.ceil(a["horizon"] / stride) - 1), grid=101)
                ev[m] = {k: e[k] for k in ("n", "bound", "anytime_valid", "clipped_differences", "mean_score_difference", "verdict", "a_better_first_index", "b_better_first_index", "diebold_mariano", "notes")}
                ev[m]["comparison_score"] = c["kind"]
                ev[m]["log_e_a_better_final"] = e["log_e_a_better"][-1] if len(e["log_e_a_better"]) else None
            out["evidence_vs_baseline"] = {"baseline": pl.BASELINE, "bound": declared, "bound_rule": rule, "models": ev,
                                           "reading": "A is the model, B the baseline: 'A better' = the model's CRPS is lower with anytime-valid evidence; 'no decision' is the usual outcome and is reported as it is."}
        neural = [m for m in a["models"] if m in self.NEURAL]
        if neural and pol.research_mode(body) == "formal":
            evs = bench_runners.distributional_evidence(r, a["horizon"], neural, a["min_train"], a["refit_every"], a["stride"], a["seed"], {"platform": "platform", "simulated": "simulated"}.get(part, "user"), result=res)
            try:
                stat = {e["candidate"]["name"]: pol.finalise_inline(self.app.root, e, "/api/distribution/walkforward") for e in evs}
            except ValueError as exc:
                raise ApiError(f"the benchmark evidence is incomplete, so no result is returned as validated: {exc}") from None
            out["benchmark_policy"] = stat
            out["validation_status"] = pol.PASSED if all(v["validation_status"] == pol.PASSED for v in stat.values()) else pol.FAILED
        notes = ["Each model is trained only on rows whose label had ended by the origin and forecasts the next-horizon return; features use returns up to the origin.",
                 "Skill is measured against the 21-day-volatility-scaled normal: beating an unconditional normal on a return series mostly shows that volatility clusters.",
                 "A historical or simulated walk-forward is not prospective evidence and not a claim of alpha."]
        return self._env("distribution_walkforward", out, part, notes, as_of=as_of)

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ conformal
    def _est_conformal(self, body):
        _choice(body, "source", ("simulated", "user"), "simulated")
        n = _num(body, "n_obs", 3000, 300, 8000, integer=True) if body.get("source", "simulated") == "simulated" else 1000
        return 0.2 + 1.2e-4 * n * len(_names(body, "methods", cf.METHODS, list(cf.METHODS)))

    def _run_conformal(self, body):
        src = _choice(body, "source", ("simulated", "user"), "simulated")
        methods = _names(body, "methods", cf.METHODS, list(cf.METHODS))
        alpha = _num(body, "alpha", 0.1, 0.01, 0.5)
        window, delay = _num(body, "window", 500, 10, 5000, integer=True), _num(body, "delay", 1, 1, 250, integer=True)
        gamma, decay = _num(body, "gamma", 0.01, 0.0005, 0.5), _num(body, "decay", 0.99, 0.5, 1.0)
        min_cal = _num(body, "min_calibration", 30, 5, 1000, integer=True)
        if min_cal > window:
            raise ApiError("min_calibration cannot exceed window")
        if src == "simulated":
            n = _num(body, "n_obs", 3000, 300, 8000, integer=True)
            at = _num(body, "shift_at", n // 2, 50, n - 50, integer=True)
            s1, s2 = _num(body, "scale_before", 1.0, 0.1, 10.0), _num(body, "scale_after", 3.0, 0.1, 10.0)
            seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
            y = np.where(np.arange(n) < at, s1, s2) * np.random.default_rng(seed).standard_normal(n)
            mid = np.zeros(n)
            desc = f"SIMULATED: N(0, scale^2) outcomes, scale {s1:g} until day {at} and {s2:g} after; the point forecast is 0 (a variance shift the conformal methods must absorb)"
            part, shift = "simulated", at
        else:
            y, mid = _vec(body, "y", 100, 8000), _vec(body, "mid", 100, 8000)
            if len(y) != len(mid):
                raise ApiError("y and mid must have the same length")
            desc, part, shift = f"your {len(y)} outcomes and point forecasts", "user_file", None
        res, series = {}, {}
        n = len(y)
        step = max(1, math.ceil(n / 800))
        roll = 100
        for m in methods:
            r = cf.online_conformal(y, mid, alpha, m, "abs", window=window, min_calibration=min_cal, delay=delay, gamma=gamma, decay=decay)
            miss = r["miss"]
            ok = ~np.isnan(miss)
            rolling = np.full(n, np.nan)
            cs = np.cumsum(np.where(ok, miss, 0.0))
            cnt = np.cumsum(ok.astype(float))
            for t in range(n):
                lo = max(0, t - roll)
                if cnt[t] - (cnt[lo] if lo else 0) >= roll // 2:
                    rolling[t] = 1.0 - (cs[t] - (cs[lo] if lo else 0)) / (cnt[t] - (cnt[lo] if lo else 0))
            res[m] = {k: r[k] for k in r if k not in ("lower", "upper", "miss", "alpha_path")}
            series[m] = {"lower": r["lower"][::step], "upper": r["upper"][::step], "alpha_path": r["alpha_path"][::step] if m == "aci" else None, "rolling_coverage": rolling[::step]}
            if shift is not None and shift + 50 < n:
                res[m]["miss_rate_first_50_after_shift"] = float(np.nanmean(miss[shift:shift + 50]))
        out = {"methods": res, "series": series, "x": list(range(0, n, step)), "y": y[::step], "alpha": alpha, "nominal": 1 - alpha, "shift_at": shift, "source_description": desc, "rolling_window": roll}
        notes = ["Split and weighted conformal have NO coverage guarantee for a time series; ACI guarantees the long-run average only (see the bound), not coverage inside a regime or given features.",
                 f"Calibration scores use only outcomes at least {delay} period(s) old at each forecast."]
        return self._env("distribution_conformal", out, part, notes)

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ ensemble
    def _est_ensemble(self, body):
        kind = _choice(body, "kind", ("pooling", "uncertainty"), "pooling")
        if kind == "pooling":
            return 0.5 + 1.5e-4 * _num(body, "n", 6000, 1000, 20000, integer=True)
        members, epochs = _num(body, "n_members", 6, 2, 12, integer=True), _num(body, "epochs", 80, 20, 150, integer=True)
        n = _num(body, "n_train", 1000, 200, 4000, integer=True)
        return 0.5 + members * (0.5 + 4e-4 * n * epochs / 80.0)

    def _run_ensemble(self, body):
        kind = _choice(body, "kind", ("pooling", "uncertainty"), "pooling")
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if kind == "pooling":
            r = en.pooling_experiment(_num(body, "n", 6000, 1000, 20000, integer=True), seed)
            r["reading"] = ["Each member is calibrated; the linear pool is NOT (its PIT variance is below the uniform 1/12: over-dispersed, intervals too wide).",
                            "The quantile average is also over-dispersed here, a little less. The beta-transformed pool repairs most of it. Pooling still lowers the CRPS: accuracy and calibration are different things."]
            r["source_description"] = r["world"]
            return self._env("distribution_ensemble", {"kind": kind, **r}, "simulated", ["SIMULATED with known truth; the pathology is a property of linear pooling of calibrated, differently-informed forecasts."])
        from ..distributional import neural as nn
        n_train, n_members, epochs = _num(body, "n_train", 1000, 200, 4000, integer=True), _num(body, "n_members", 6, 2, 12, integer=True), _num(body, "epochs", 80, 20, 150, integer=True)
        rng = np.random.default_rng(seed)
        x = rng.uniform(-2.0, 2.0, n_train)
        sig = 0.15 + 0.25 * (x > 0)
        y = np.sin(1.5 * x) + sig * rng.standard_normal(n_train)
        grid = np.r_[np.linspace(-2.5, 2.5, 60)]
        members = en.bootstrap_ensemble(lambda: nn.ProbabilisticNN(epochs=epochs, seed=seed + 3, hidden=(24, 24)), x[:, None], y, grid[:, None], n_members=n_members, seed=seed + 2)
        d = en.decompose_uncertainty(members)
        true_sig = 0.15 + 0.25 * (grid > 0)
        inside = np.abs(grid) <= 2.0
        out = {"kind": kind, "grid": grid, "mean": d["mean"], "aleatoric": d["aleatoric"], "epistemic": d["epistemic"], "total": d["total"], "true_noise_variance": true_sig ** 2, "true_mean": np.sin(1.5 * grid),
               "training_range": [-2.0, 2.0], "n_members": n_members, "summary": {"aleatoric_inside": float(d["aleatoric"][inside].mean()), "true_noise_inside": float((true_sig[inside] ** 2).mean()),
                                                                                    "epistemic_inside": float(d["epistemic"][inside].mean()), "epistemic_outside": float(d["epistemic"][~inside].mean())},
               "source_description": "SIMULATED: y = sin(1.5 x) + noise with sd 0.15 for x <= 0 and 0.40 for x > 0, trained on x in [-2, 2] only (known noise)"}
        out["reading"] = ["Aleatoric = mean of the members' variances (noise they believe in); epistemic = variance of their means (disagreement). Outside the training range the members disagree: epistemic uncertainty rises while the noise level does not."]
        return self._env("distribution_ensemble", out, "simulated", ["SIMULATED known-noise world. A bootstrap ensemble of NEURAL members extrapolates differently; tree ensembles extrapolate flat and would show no epistemic uncertainty outside the data."])

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ tail
    def _est_tail(self, body):
        self._check_source(body)
        return 0.5 + 2e-4 * _num(body, "n_train", 4000, 500, 20000, integer=True)

    def _run_tail(self, body):
        src = _choice(body, "source", SOURCES, "simulated")
        tf = _num(body, "tail_fraction", 0.10, 0.02, 0.25)
        levels = (0.05, 0.01, 0.005)
        if src == "simulated":
            nu = _num(body, "nu", 4.0, 2.5, 30.0)
            n_train, n_test = _num(body, "n_train", 4000, 500, 20000, integer=True), _num(body, "n_test", 20000, 1000, 50000, integer=True)
            seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
            scale = math.sqrt((nu - 2.0) / nu)
            rng = np.random.default_rng(seed)
            z_train, z_test = rng.standard_t(nu, n_train) * scale, rng.standard_t(nu, n_test) * scale
            true_q = {f"{p:g}": float(st.t.ppf(p, nu) * scale) for p in (0.05, 0.01, 0.005, 0.001)}
            desc = f"SIMULATED: unit-variance Student t with {nu:g} degrees of freedom (known tail); standardised outcomes of a forecaster that knows the scale exactly"
            part = "simulated"
        else:
            r, part, desc, _, _ = self._returns(body, 3000)
            lam = 0.94
            s2 = np.empty(len(r))
            s2[0] = np.var(r[:60])
            for t in range(1, len(r)):
                s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2                                         # sigma_t uses returns up to t - 1 only
            z = r / np.sqrt(s2)
            cut = len(z) // 2
            z_train, z_test = z[60:cut], z[cut:]
            true_q = None
            n_train, n_test = len(z_train), len(z_test)
            desc += "; residuals standardised by an EWMA (0.94) volatility that uses returns up to the previous day; the tail is fitted on the first half and tested on the second"
        evt = tl.ConditionalEVT(tf).fit(z_train)
        emp = lambda p: np.quantile(z_train, np.atleast_1d(p))
        gauss = lambda p: st.norm.ppf(np.atleast_1d(p)) * z_train.std() + z_train.mean()
        es = {p: evt.expected_shortfall_z(p) for p in levels if p < tf}
        methods = {"evt": evt.zq, "gaussian": gauss, "empirical": emp}
        back = {k: tl.tail_backtest(z_test, np.zeros(len(z_test)), np.ones(len(z_test)), f, levels=levels, es_z=es if k == "evt" else None) for k, f in methods.items()}
        qrows = []
        for p in (0.05, 0.01, 0.005, 0.001):
            row = {"level": p, "evt": float(evt.zq([p])[0]), "gaussian": float(gauss([p])[0]), "empirical": float(emp([p])[0])}
            if true_q is not None:
                row["truth"] = true_q[f"{p:g}"]
            qrows.append(row)
        out = {"quantiles": qrows, "backtest": back, "evt": evt.diagnostics(), "n_train": n_train, "n_test": n_test, "source_description": desc,
               "histogram": {"edges": list(np.linspace(float(np.quantile(z_test, 0.001)), float(np.quantile(z_test, 0.999)), 41)), "z_test": z_test[:3000]}}
        notes = ["The Gaussian understates extreme quantiles of a heavy-tailed series; the generalised Pareto tail is estimated from the exceedances (see the count) and levels below 1/n are extrapolations.",
                 "The expected-shortfall test is a screening test with low power at 0.5%."]
        return self._env("distribution_tail", out, part, notes)

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ joint
    def _est_joint(self, body):
        self._check_source(body)
        return 0.6 + _num(body, "n_origins", 16, 4, jt.MAX_ORIGINS, integer=True) * (0.02 + 0.00004 * _num(body, "n_paths", 1500, 200, 8000, integer=True)) + 0.7 * math.ceil(_num(body, "n_origins", 16, 4, jt.MAX_ORIGINS, integer=True) / _num(body, "refit_every", 8, 1, 60, integer=True))

    def _run_joint(self, body):
        src = _choice(body, "source", SOURCES, "simulated")
        horizon, n_origins = _num(body, "horizon", 10, 5, 63, integer=True), _num(body, "n_origins", 16, 4, jt.MAX_ORIGINS, integer=True)
        n_paths, refit = _num(body, "n_paths", 1500, 200, 8000, integer=True), _num(body, "refit_every", 8, 1, 60, integer=True)
        window = _num(body, "window", 750, 300, 3000, integer=True)
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        oracle = None
        if src == "simulated":
            n = _num(body, "n_obs", 2600, 1000, 6000, integer=True)
            nu, gamma = _num(body, "nu", 8.0, 3.0, 60.0), _num(body, "leverage", 0.12, 0.0, 0.3)
            w = jt.gjr_series(n, omega=3e-6, alpha=0.05, gamma=gamma, beta=0.88, nu=nu, seed=seed)
            r, part, desc = w["returns"], "simulated", f"SIMULATED: GJR-GARCH(1,1) with t({nu:g}) innovations and leverage {gamma:g} (known truth)"
            p = w["params"]
            oracle = lambda t: jt.paths_to_plane(jt.gjr_paths(p, w["e"][t - 1], w["h"][t - 1], horizon, n_paths, seed=t))
        else:
            r, part, desc, _, as_of = self._returns(body)
        res = jt.walk_forward(r, horizon=horizon, window=window, n_origins=n_origins, n_paths=n_paths, refit_every=refit, seed=seed, oracle=oracle)
        fit = jt.JointReturnVol().fit(r[-window:])
        plane = fit.forecast(r[-window:], horizon, 1500, seed=seed)["plane"]
        out = {**{k: v for k, v in res.items() if k != "per_origin_energy_score"}, "per_origin_energy_score": res["per_origin_energy_score"], "summary_latest": jt.summarise(plane), "scatter": plane[:500], "source_description": desc}
        notes = ["The joint law is the one GJR-GARCH-t mechanism simulated forward: the dependence between return and volatility comes from the leverage term and the shared shocks, not from a fitted copula.",
                 "With few origins the energy-score difference to the independent-margin version is small and is not claimed as significant."]
        return self._env("distribution_joint", out, part, notes)

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ multivariate
    def _est_multivariate(self, body):
        src = _choice(body, "source", SOURCES, "simulated")
        if src == "platform":
            cols = list(self.app.builder.default_bundle().prices.columns)
            tk = body.get("tickers", cols[:10])
            if not isinstance(tk, list) or not 3 <= len(tk) <= 15 or not all(isinstance(t, str) and t in cols for t in tk) or len(set(tk)) != len(tk):
                raise ApiError(f"tickers must be 3 to 15 distinct names from {cols}")
        elif src == "user":
            _matrix(body, "returns", (60, 6000), (3, 15))
        d = _num(body, "dimension", 10, 3, 30, integer=True)
        mo = _num(body, "max_origins", 300, 50, 600, integer=True)
        return 0.4 + mo * (0.0015 + 4e-5 * d * d) * 3.0

    def _run_multivariate(self, body):
        src = _choice(body, "source", SOURCES, "simulated")
        window, mo = _num(body, "window", 120, 40, 600, integer=True), _num(body, "max_origins", 300, 50, 600, integer=True)
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if src == "simulated":
            d, nu, rho = _num(body, "dimension", 10, 3, 30, integer=True), _num(body, "nu", 4.0, 2.5, 60.0), _num(body, "rho", 0.5, 0.0, 0.95)
            n = window + mo + 5
            rng = np.random.default_rng(seed)
            S = np.full((d, d), rho) + (1 - rho) * np.eye(d)
            R = rng.multivariate_normal(np.zeros(d), S, n) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None] * 0.01
            part, desc, as_of = "simulated", f"SIMULATED: {d}-dimensional multivariate t with {nu:g} degrees of freedom and equicorrelation {rho:g} (known truth)", None
        elif src == "platform":
            bundle = self.app.builder.default_bundle()
            cols = list(bundle.prices.columns)
            tk = body.get("tickers", cols[:10])
            if not isinstance(tk, list) or not 3 <= len(tk) <= 15 or not all(isinstance(t, str) and t in cols for t in tk) or len(set(tk)) != len(tk):
                raise ApiError(f"tickers must be 3 to 15 distinct names from {cols}")
            px = bundle.prices[tk].dropna()
            R = np.log(px).diff().dropna().to_numpy()
            part, desc, as_of = "platform", f"HISTORICAL: daily log returns of {len(tk)} platform assets, {len(R)} days to {px.index[-1].date()}", px.index[-1]
            if len(R) < window + 60:
                raise ApiError("not enough rows for that window")
        else:
            R = _matrix(body, "returns", (window + 40, 6000), (3, 15))
            part, desc, as_of = "user_file", f"your {len(R)} x {R.shape[1]} returns", None
        res = mv.walk_forward(R, window=window, n_draws=150, seed=seed, max_origins=mo)
        for m in res["models"].values():
            m.pop("per_origin_log_score", None)
        res["source_description"] = desc
        return self._env("distribution_multivariate", res, part, ["Lower is better for every score. The energy score is dominated by the margins and barely sees a wrong correlation; the variogram score is the sensitive one.",
                                                                 "The forecast scales one-day mean and covariance and ignores multivariate volatility dynamics beyond the window or EWMA decay."], as_of=as_of)

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ bayes
    def _est_bayes(self, body):
        kind = _choice(body, "kind", ("sbc", "ppc", "decompose"), "sbc")
        if kind == "sbc":
            return 0.2 + _num(body, "n_rep", 300, 50, 1000, integer=True) * (2.5e-3 + 3e-6 * _num(body, "n", 30, 10, 1000, integer=True))
        return 0.2

    def _run_bayes(self, body):
        kind = _choice(body, "kind", ("sbc", "ppc", "decompose"), "sbc")
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if kind == "sbc":
            r = dn.simulation_based_calibration(_num(body, "n_rep", 300, 50, 1000, integer=True), _num(body, "n", 30, 10, 1000, integer=True), _num(body, "p", 2, 1, 5, integer=True), 99, seed)
            r["reading"] = "ranks of the true parameters among 99 posterior draws are uniform when the posterior is computed correctly (chi-square p per parameter)"
            return self._env("distribution_bayes", {"kind": kind, **r, "source_description": "SIMULATED: parameters drawn from the prior, data from the model, posterior fitted"}, "simulated", ["A test of the implementation, not of any market model."])
        n, p = _num(body, "n", 300, 30, 3000, integer=True), _num(body, "p", 2, 1, 5, integer=True)
        misfit = _choice(body, "misfit", ("none", "heteroskedastic", "heavy_tails"), "none")
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, p))
        beta = np.r_[1.0, -0.7, np.zeros(max(p - 2, 0))][:p]
        noise = rng.standard_normal(n) if misfit == "none" else (np.exp(0.8 * X[:, 0]) * rng.standard_normal(n) if misfit == "heteroskedastic" else rng.standard_t(2.5, n))
        y = 0.5 + X @ beta + noise
        m = dn.BayesianLinear().fit(X, y)
        if kind == "ppc":
            r = m.posterior_predictive_check(X, y, 500, seed)
            r["misfit_planted"] = misfit
            return self._env("distribution_bayes", {"kind": kind, **r, "source_description": f"SIMULATED linear data with misfit: {misfit}"}, "simulated", ["A flagged statistic marks the planted misfit; Bayesian p-values are conservative."])
        xs = np.vstack([np.zeros((1, p)), np.full((1, p), 3.0), np.full((1, p), 6.0)])
        dec = m.decompose(xs)
        return self._env("distribution_bayes", {"kind": kind, "points": xs, "aleatoric": dec["aleatoric"], "epistemic": dec["epistemic"], "diagnostics": m.diagnostics(), "source_description": "SIMULATED linear data"}, "simulated",
                         ["Epistemic variance grows with the leverage of the point (distance from the data); aleatoric variance does not."])

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ portfolio
    def _np_args(self, body: dict) -> dict:
        """The validated arguments of the net-of-cost evaluation (kind ``net``): checked before anything is computed, so a bad ticker or model is a 400 and not a failed job."""
        cols = list(self.app.builder.default_bundle().prices.columns)
        default = [t for t in ("SPY", "TLT", "GLD", "EFA", "IWM", "LQD") if t in cols] or cols[:6]
        raw = body.get("tickers", default)
        if isinstance(raw, str):
            raw = [x for x in raw.replace(",", " ").split() if x]
        if not isinstance(raw, list) or not all(isinstance(t, str) for t in raw) or not 2 <= len(raw) <= npf.MAX_ASSETS or len(set(raw)) != len(raw) or any(t not in cols for t in raw):
            raise ApiError(f"tickers must be 2 to {npf.MAX_ASSETS} different tickers of {cols}")
        return {"tickers": raw, "horizon": _num(body, "horizon", 21, 5, 63, integer=True), "models": _names(body, "models", npf.MODELS, ["constant_normal", "vol_scaled_normal", "bayes_linear"]),
                "rules": _names(body, "rules", npf.RULES, list(npf.RULES)), "min_train": _num(body, "min_train", 750, 250, 4000, integer=True), "refit_every": _num(body, "refit_every", 8, 1, 100, integer=True),
                "cost_bps": _num(body, "cost_bps", 5.0, 0.0, 200.0), "risk_aversion": _num(body, "risk_aversion", 5.0, 0.5, 30.0), "max_weight": _num(body, "max_weight", 0.35, 0.05, 1.0),
                "n_scenarios": _num(body, "n_scenarios", 1500, 500, 6000, integer=True), "seed": _num(body, "seed", 0, 0, 10 ** 6, integer=True), "rows": _num(body, "rows", 2400, 1500, pl.MAX_ROWS, integer=True)}

    def _est_portfolio(self, body):
        kind = _choice(body, "kind", ("study", "decision", "net"), "study")
        if kind == "net":
            a = self._np_args(body)
            if a["max_weight"] * len(a["tickers"]) < 1.0:
                raise ApiError(f"a cap of {a['max_weight']:g} on {len(a['tickers'])} assets cannot be fully invested: raise the cap to at least {1.0 / len(a['tickers']):.3f}")
            return 2.0 * npf.estimate_seconds(len(a["tickers"]), a["rows"], a["models"], a["rules"], a["horizon"], a["min_train"], a["refit_every"], a["n_scenarios"])
        if kind == "decision":
            return 0.4 + 1.5e-4 * _num(body, "n_scenarios", 6000, 1000, 12000, integer=True)
        n, reps = _num(body, "n_train", 3000, 300, 10000, integer=True), _num(body, "n_rep", 10, 3, 30, integer=True)
        return 0.5 + reps * (0.03 + 1.2e-5 * n) * (3.0 if _bool(body, "include_cvar", False) else 1.0)

    @staticmethod
    def _margins(body: dict) -> list:
        raw = body.get("margins")
        if not isinstance(raw, list) or not 2 <= len(raw) <= 10:
            raise ApiError("margins must be a list of 2 to 10 forecast distributions")
        out = []
        for i, m in enumerate(raw):
            if not isinstance(m, dict) or set(m) - {"family", "mean", "sd", "nu", "crash"}:
                raise ApiError(f"margin {i}: a JSON object with family, mean, sd (and nu or crash)")
            fam = _choice(m, "family", ("normal", "student_t", "crash"), "normal")
            if fam == "crash":
                out.append(pf.crash_margin(_choice(m, "crash", ("mild_skew", "skew"), "skew")))
                continue
            mean, sd = _num(m, "mean", 0.01, -0.5, 0.5), _num(m, "sd", 0.04, 1e-4, 1.0)
            out.append(Normal([mean], [sd]) if fam == "normal" else StudentT([mean], [sd * math.sqrt((_num(m, "nu", 5.0, 2.5, 60.0) - 2.0) / _num(m, "nu", 5.0, 2.5, 60.0))], _num(m, "nu", 5.0, 2.5, 60.0)))
        return out

    def _run_portfolio(self, body):
        kind = _choice(body, "kind", ("study", "decision", "net"), "study")
        ra = _num(body, "risk_aversion", 5.0, 0.5, 30.0)
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if kind == "net":
            a = self._np_args(body)
            prices = self.app.builder.default_bundle().prices[a["tickers"]].dropna().astype(float)
            rows = a.pop("rows")
            tickers = a.pop("tickers")
            r = npf.evaluate(prices.iloc[-(rows + 1):], tickers, **a)
            r["kind"] = kind
            r["source_description"] = f"HISTORICAL: the platform's bundled daily prices of {', '.join(tickers)} ({r['evaluation_first_day']} to {r['evaluation_last_day']}), walk-forward forecasts and books, net of {a['cost_bps']:g} bps per unit of turnover"
            r["reading"] = [r["summary"]["reading"],
                            "The comparison that isolates what a forecast DISTRIBUTION adds is within a model (the CVaR book against the mean-variance book of the same forecasts) and against the book with no forecaster; the plain net Sharpe of a book also contains the effect of the estimation window of the mean."]
            return self._env("distribution_net_portfolio", r, "platform", ["One historical path of a small universe, with the multiple candidates accounted for in the tests; not prospective evidence and not a claim of alpha. Negative and null results are shown as they are.",
                                                                   "The books are long-only, fully invested with a per-asset cap; the Gaussian copula in the CVaR book has no tail dependence."], as_of=prices.index[-1])
        if kind == "study":
            world = _choice(body, "world", ("gaussian", "mild_skew", "skew"), "skew")
            r = pf.compare_point_and_distribution(world, _num(body, "n_train", 3000, 300, 10000, integer=True), _num(body, "n_rep", 10, 3, 30, integer=True), ra, 100000, seed, include_cvar=_bool(body, "include_cvar", False))
            r["source_description"] = f"SIMULATED: {r['description']}"
            r["reading"] = ["Books are evaluated on 100000 draws of the TRUE law. 'utility' is the CRRA expected-utility book on the whole empirical distribution; 'point' is mean-variance on the sample mean and covariance (the same preference, estimated from two moments).",
                            "When the truth is Gaussian the two coincide; the distribution helps only when a tail the moments cannot see matters to the investor AND there is enough data to estimate it."]
            return self._env("distribution_portfolio", {"kind": kind, **r}, "simulated", ["The simulated-truth study of S10.0.16/S10.0.18; the CVaR book expresses a different risk preference and is not a like-for-like comparison."])
        margins = self._margins(body)
        corr = None
        if body.get("rho") is not None:
            rho = _num(body, "rho", 0.3, -0.2, 0.95)
            d = len(margins)
            corr = np.full((d, d), rho) + (1 - rho) * np.eye(d)
        out = pf.decision_changes(margins, corr, ra, _num(body, "n_scenarios", 6000, 1000, 12000, integer=True), seed)
        out["source_description"] = "forecast distributions you specified (one row each), joined by an equicorrelated Gaussian copula" if corr is not None else "forecast distributions you specified, independent"
        out["kind"] = kind
        return self._env("distribution_portfolio", out, "user_file", ["The decision uses the forecast distributions; a point-forecast rule sees only their mean and covariance."])

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ audit
    def _est_audit(self, body):
        self._check_source(body)
        a = self._wf_args(body)
        n = {"simulated": _num(body, "n_obs", 2000, 600, 4000, integer=True), "platform": _num(body, "rows", 2000, 600, 4000, integer=True), "user": _nlist(body, "returns", 1000)}[_choice(body, "source", SOURCES, "simulated")]
        _num(body, "cut", None, 300, 7000, integer=True)
        _num(body, "nu", 6.0, 2.5, 60.0)
        stride = a["stride"] or a["horizon"]
        return 3.0 * pl.estimate_seconds(a["models"], n, a["horizon"], stride, a["refit_every"], a["min_train"]) + 0.3

    def _run_audit(self, body):
        r, part, desc, _, as_of = self._returns(body, 2000)
        a = self._wf_args(body)
        cut = _num(body, "cut", None, 300, 7000, integer=True) or int(0.7 * len(r))
        res = pl.audit(r, cut, models=a["models"], seed=a["seed"], horizon=a["horizon"], min_train=a["min_train"], refit_every=a["refit_every"], **({"stride": a["stride"]} if a["stride"] else {}))
        res["source_description"] = desc
        return self._env("distribution_audit", res, part, ["Passing means the forecasts issued by the cut are bit-identical when everything after the cut is replaced by noise; it checks THIS pipeline, not any other code."], as_of=as_of)

    # ------------------------------------------------------------------------------------------------------------------------------------------------------ evidence
    def _est_evidence(self, body):
        return 0.2 + 2e-4 * _nlist(body, "score_a", 100)

    def _run_evidence(self, body):
        a, b = _vec(body, "score_a", 20, 5000), _vec(body, "score_b", 20, 5000)
        if len(a) != len(b):
            raise ApiError("score_a and score_b must have the same length")
        r = evd.compare_scores(a, b, _num(body, "bound", None, 1e-12, 1e6), _num(body, "alpha", 0.05, 0.001, 0.4), _num(body, "stride", 1, 1, 250, integer=True), _num(body, "lag", 0, 0, 250, integer=True), 101)
        r["source_description"] = f"your two score series of {len(a)} forecasts (lower is better)"
        return self._env("distribution_evidence", r, "user_file", ["A is better when its scores are lower. Without a declared bound the result is not anytime-valid."])


ALLOWED = {
    "score": {"source", "world", "n", "seed", "forecast", "y", "mu", "sigma", "family", "nu", "stride", "lag"},
    "propriety": {"score", "truth", "n", "seed", "nu"},
    "worlds": {"world", "n_train", "n_test", "models", "seed", "research_mode"},
    "walkforward": {"source", "n_obs", "nu", "seed", "ticker", "rows", "returns", "horizon", "models", "min_train", "refit_every", "stride", "bound", "evidence", "research_mode"},
    "conformal": {"source", "n_obs", "shift_at", "scale_before", "scale_after", "seed", "y", "mid", "methods", "alpha", "window", "delay", "gamma", "decay", "min_calibration"},
    "ensemble": {"kind", "n", "seed", "n_train", "n_members", "epochs", "research_mode"},
    "tail": {"source", "nu", "n_train", "n_test", "seed", "tail_fraction", "ticker", "rows", "returns", "n_obs"},
    "joint": {"source", "n_obs", "nu", "leverage", "seed", "horizon", "n_origins", "n_paths", "refit_every", "window", "ticker", "rows", "returns"},
    "multivariate": {"source", "dimension", "nu", "rho", "window", "max_origins", "seed", "tickers", "returns"},
    "bayes": {"kind", "n_rep", "n", "p", "seed", "misfit"},
    "portfolio": {"kind", "world", "n_train", "n_rep", "risk_aversion", "include_cvar", "seed", "margins", "rho", "n_scenarios", "tickers", "horizon", "models", "rules", "min_train", "refit_every", "cost_bps", "max_weight", "rows"},
    "audit": {"source", "n_obs", "nu", "seed", "ticker", "rows", "returns", "horizon", "models", "min_train", "refit_every", "stride", "cut", "research_mode"},
    "evidence": {"score_a", "score_b", "bound", "alpha", "stride", "lag"},
}
