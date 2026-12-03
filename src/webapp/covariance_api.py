"""The Covariance research endpoints (MASTER_SPEC section 8): estimators, spectra before and after cleaning, an out-of-sample comparison with intervals, simulations with a known truth, SPD geometry, regime mixtures,
dependence and tail dependence over time, and realised kernels on supplied intraday returns.

``GET  /api/covariance/catalog``      the estimators with their assumptions, parameters and references, the sources, the size limits
``POST /api/covariance/estimate``     one estimator on a source: matrix, correlation, spectrum before / after, intensities, positive-definiteness check
``POST /api/covariance/compare``      the rolling out-of-sample comparison of several estimators (``portfolio/cov_compare.py``), with paired HAC intervals
``POST /api/covariance/study``        Monte-Carlo estimation losses on SIMULATED returns with a known covariance (synthetic)
``POST /api/covariance/geometry``     affine-invariant and log-Euclidean distances between estimators, their Frechet mean, the geodesic between two of them
``POST /api/covariance/mixture``      a mixture of regime covariances weighted by regime probabilities you supply (filtered, not smoothed)
``POST /api/covariance/dependence``   rolling dependence, tail dependence and a DCC copula for two series, with an out-of-sample log-score comparison
``POST /api/covariance/realised``     realised covariance and kernels from intraday returns you supply, or from a simulation with microstructure noise (daily data are refused)

**Sources** (``source`` in every body that takes data, labelled in the reply as ``platform``, ``user_file`` or ``simulated``): ``platform`` - tickers from the platform's bundled daily price files (the offline data in
``data/raw``; nothing is downloaded here); ``user`` - a ``returns`` matrix (rows = dates, oldest first) you paste; ``simulated`` - the factor-model generator of ``cov_compare.simulate_factor_returns`` (the truth is
known and reported). Nothing here reads a saved experiment's returns: a covariance estimate is not about a strategy, and the protected test and forward segments are never touched.

Sizes are capped so that a request answers in seconds (rows <= 5000, assets <= 40, compare cost budget); anything larger is refused with the reason.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..assets import common
from ..portfolio import cov_advanced as ca
from ..portfolio import cov_compare as cc
from ..portfolio import cov_realised as cr
from ..portfolio import cov_registry as reg
from ..portfolio import cov_spd as spd
from .api import ApiError
from .payload import clean

MAX_ROWS = 5000
MAX_ASSETS = 40
MAX_INTRADAY = 60000
COST = {"fast": 1.0, "medium": 6.0, "slow": 40.0}
COMPARE_BUDGET = 900.0
SIM_LIMITS = {"n_obs": (60, MAX_ROWS), "n_assets": (3, MAX_ASSETS), "n_factors": (1, 8), "nu": (2.5, 100.0), "seed": (0, 10 ** 6), "factor_strength": (0.2, 5.0)}
REFERENCES = {
    "ledoit_wolf_2004": "Ledoit and Wolf (2004) JMVA 88(2):365-411 and J. Portfolio Management 30(4):110-119", "ledoit_wolf_2020": "Ledoit and Wolf (2020) Annals of Statistics 48(5):3043-3065",
    "poet": "Fan, Liao and Mincheva (2013) JRSS B 75(4):603-680", "tyler": "Tyler (1987) Annals of Statistics 15(1):234-251", "bnhls": "Barndorff-Nielsen, Hansen, Lunde and Shephard (2008) Econometrica 76(6):1481-1536; (2011) J. Econometrics 162(2):149-169",
    "pennec": "Pennec, Fillard and Ayache (2006) IJCV 66(1):41-66", "mp": "Marchenko and Pastur (1967) Mathematics of the USSR-Sbornik 1(4):457-483", "bbp": "Bun, Bouchaud and Potters (2017) Physics Reports 666:1-109"}


def _bool(body: dict, key: str, default: bool = False) -> bool:
    """A strict boolean (mirrors ``sequential_api._bool``): JSON true/false or the strings 'true'/'false'; anything else is refused (``bool('false')`` would be True)."""
    v = body.get(key, default)
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    raise ApiError(f"{key} must be true or false")


def _method_names(raw, lo: int, hi: int) -> list:
    """A list of ``lo``..``hi`` known estimator names; non-string (unhashable or otherwise) members are refused, not looked up."""
    if not isinstance(raw, list) or not lo <= len(raw) <= hi:
        raise ApiError(f"methods must be a list of {lo} to {hi} estimator names")
    bad = [m for m in raw if not isinstance(m, str) or m not in reg.SPECS]
    if bad:
        raise ApiError(f"unknown method(s) {[m if isinstance(m, str) else type(m).__name__ for m in bad]}; the methods are {sorted(reg.SPECS)}")
    return raw


def _params_by_method(body: dict) -> dict | None:
    """``params`` of the multi-method endpoints: an object mapping a method name to an object of its parameters (or absent)."""
    raw = body.get("params")
    if raw is None:
        return None
    if not isinstance(raw, dict) or any(not isinstance(v, dict) and v is not None for v in raw.values()):
        raise ApiError("params must be an object mapping an estimator name to an object of its parameters")
    return raw


def _only(body: dict, allowed: set, path: str) -> None:
    if not isinstance(body, dict):
        raise ApiError(f"{path} takes a JSON object")
    extra = set(body) - allowed
    if extra:
        raise ApiError(f"{path} has no setting {sorted(extra)[0]!r}; it takes {sorted(allowed)}")


def _num(body: dict, key: str, default, lo: float, hi: float, integer: bool = False):
    raw = body.get(key, default)
    if raw is None:
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise ApiError(f"{key} must be a number") from None
    if not np.isfinite(v) or not lo <= v <= hi:
        raise ApiError(f"{key} must be between {lo:g} and {hi:g}")
    return int(v) if integer else v


SOURCE_KEYS = {"source", "tickers", "rows", "returns", "columns", "n_obs", "n_assets", "n_factors", "tails", "nu", "seed", "factor_strength", "sparse_pairs"}


class Data:
    """A loaded return panel with its provenance."""

    def __init__(self, x: np.ndarray, names: list, part: str, description: str, truth: np.ndarray | None = None, index=None, sim: dict | None = None):
        self.x, self.names, self.part, self.description, self.truth, self.index, self.sim = x, names, part, description, truth, index, sim

    @property
    def data_kind(self) -> str:
        return {"simulated": "synthetic", "platform": "historical", "user_file": "user-supplied"}[self.part]


class CovarianceApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/covariance/catalog": self.catalog}

    def post_routes(self) -> dict:
        p = "/api/covariance/"
        return {p + "estimate": self.estimate, p + "compare": self.compare, p + "study": self.study, p + "geometry": self.geometry, p + "mixture": self.mixture, p + "dependence": self.dependence, p + "realised": self.realised}

    # ------------------------------------------------------------------------------------------------------------------------------ data
    def _platform_returns(self) -> pd.DataFrame:
        prices = self.app.builder.default_bundle().prices
        return prices.pct_change().iloc[1:]

    def _load(self, body: dict, minimum_assets: int = 2) -> Data:
        src = str(body.get("source", "simulated"))
        if src == "simulated":
            n_obs = _num(body, "n_obs", 750, *SIM_LIMITS["n_obs"], integer=True)
            n_assets = _num(body, "n_assets", 20, *SIM_LIMITS["n_assets"], integer=True)
            k = _num(body, "n_factors", 3, *SIM_LIMITS["n_factors"], integer=True)
            tails = str(body.get("tails", "gaussian"))
            if tails not in ("gaussian", "student"):
                raise ApiError("tails must be gaussian or student")
            nu = _num(body, "nu", 5.0, *SIM_LIMITS["nu"])
            seed = _num(body, "seed", 0, *SIM_LIMITS["seed"], integer=True)
            strength = _num(body, "factor_strength", 1.0, *SIM_LIMITS["factor_strength"])
            sim = cc.simulate_factor_returns(n_obs, n_assets, k, seed, tails, nu, strength, sparse_pairs=_bool(body, "sparse_pairs"))
            desc = f"SIMULATED: {n_obs} days of {n_assets} assets from a {k}-factor model with known covariance, {tails} tails" + (f" (nu {nu:g})" if tails == "student" else "") + f", seed {seed}"
            return Data(sim["returns"], [f"S{i + 1}" for i in range(n_assets)], "simulated", desc, sim["true_cov"], None, sim)
        if src == "platform":
            frame = self._platform_returns()
            tickers = body.get("tickers") or list(frame.columns)
            if not isinstance(tickers, list):
                raise ApiError("tickers must be a list")
            tickers = [str(t).upper() for t in tickers]
            missing = [t for t in tickers if t not in frame.columns]
            if missing:
                raise ApiError(f"no bundled price file for {missing}; the offline platform data holds {sorted(frame.columns)}")
            frame = frame[tickers].dropna(how="any")
            rows = _num(body, "rows", min(len(frame), 1500), 60, MAX_ROWS, integer=True)
            frame = frame.iloc[-rows:]
            if len(tickers) > MAX_ASSETS or len(tickers) < minimum_assets:
                raise ApiError(f"choose between {minimum_assets} and {MAX_ASSETS} tickers")
            return Data(frame.to_numpy(dtype=float), list(frame.columns), "platform", f"daily returns of {', '.join(tickers)} from the platform's bundled price files, {frame.index[0].date()} to {frame.index[-1].date()} ({len(frame)} days, adjusted closes)", None, frame.index)
        if src == "user":
            raw = body.get("returns")
            if not isinstance(raw, list) or not raw or not all(isinstance(r, list) for r in raw):
                raise ApiError("returns must be a list of rows (one list of numbers per date, oldest first)")
            if len(raw) > MAX_ROWS or len(raw[0]) > MAX_ASSETS or len(raw) * len(raw[0]) > 200000:
                raise ApiError(f"at most {MAX_ROWS} rows and {MAX_ASSETS} columns")
            try:
                x = np.array([[float(v) for v in r] for r in raw], dtype=float)
            except (TypeError, ValueError):
                raise ApiError("returns must contain only numbers") from None
            if x.ndim != 2 or x.shape[1] < minimum_assets or x.shape[0] < 30:
                raise ApiError(f"returns need at least 30 rows and {minimum_assets} columns of equal length")
            if not np.all(np.isfinite(x)):
                raise ApiError("returns contain a missing or infinite value; remove or fill it first (dropping a row is a choice the estimators cannot make for you)")
            names = body.get("columns")
            names = [str(c) for c in names] if isinstance(names, list) and len(names) == x.shape[1] else [f"X{i + 1}" for i in range(x.shape[1])]
            return Data(x, names, "user_file", f"your {x.shape[0]} x {x.shape[1]} returns matrix", None)
        raise ApiError("source must be simulated, platform or user")

    def _envelope(self, kind: str, data: Data | None, out: dict, notes: list, warnings: list | None = None) -> dict:
        part = data.part if data is not None else "simulated"
        body = {**out, "source_description": data.description if data is not None else "simulated", "data_kind": data.data_kind if data is not None else "synthetic"}
        for reserved in ("notes", "warnings", "source", "sources", "kind", "as_of"):
            if reserved in body:
                body[f"method_{reserved}"] = body.pop(reserved)
        return clean(common.envelope(kind, body, {"covariance": part}, warnings or [], None, notes))

    # ------------------------------------------------------------------------------------------------------------------------------ routes
    def catalog(self, q: dict | None = None) -> dict:
        try:
            tickers = sorted(self._platform_returns().columns)
        except Exception:                                                           # no bundled data in this checkout: the other sources still work
            tickers = []
        return clean({"estimators": reg.catalogue(), "references": REFERENCES, "sources": ["simulated", "platform", "user"], "platform_tickers": tickers,
                      "limits": {"rows": MAX_ROWS, "assets": MAX_ASSETS, "intraday_rows": MAX_INTRADAY, "simulation": {k: list(v) for k, v in SIM_LIMITS.items()}, "compare_budget": COMPARE_BUDGET, "cost": COST},
                      "defaults": {"window": 252, "step": 21, "perturb": 0, "baseline": "sample", "level": 0.95},
                      "notes": ["A covariance estimate is a number estimated from data: it carries an estimation error that the comparison tab measures out of sample.",
                                "Realised covariance and kernels need intraday returns, which the platform does not hold: they run on arrays you supply or on simulations only.",
                                "Simulated results are labelled synthetic and show recovery of a known structure, not performance on markets."]})

    def estimate(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"method", "params", "window"}, "/api/covariance/estimate")
        method = body.get("method", "lw_constant_correlation")
        if not isinstance(method, str) or method not in reg.SPECS:
            raise ApiError(f"unknown method {method if isinstance(method, str) else type(method).__name__!r}; the methods are {sorted(reg.SPECS)}")
        params = body.get("params")
        if params is not None and not isinstance(params, dict):
            raise ApiError("params must be an object of this estimator's parameters")
        d = self._load(body, reg.SPECS[method].min_assets)
        x = d.x
        window = _num(body, "window", None, 40, MAX_ROWS, integer=True)
        if window:
            x = x[-window:]
        flat = [d.names[i] for i in np.flatnonzero(np.ptp(x, axis=0) == 0)]
        if flat:
            raise ApiError(f"column(s) {flat} are constant over the rows used: their variance is zero, so correlations and the spectrum panel are undefined; remove them or use more rows")
        try:
            est, chk = reg.estimate(method, x, params)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        t, n = x.shape
        sample = ca.sample_covariance_array(x)
        lam_s = np.sort(np.linalg.eigvalsh(sample))[::-1]
        lam_e = np.sort(np.linalg.eigvalsh(est.cov))[::-1]
        q = n / (t - 1)
        s2, k = ca.fit_noise_variance(np.clip(lam_s, 0, None), q)
        lo, hi = ca.mp_edges(q, s2)
        sd = np.sqrt(np.diag(est.cov))
        corr = est.cov / np.outer(sd, sd)
        sdv = np.sqrt(np.diag(sample))
        out = {"method": method, "label": reg.SPECS[method].label, "family": reg.SPECS[method].family, "assumptions": reg.SPECS[method].assumptions, "reference": reg.SPECS[method].reference, "assets": d.names, "n_obs": int(t), "n_assets": int(n),
               "q": float(q), "units": "per day", "covariance": est.cov, "correlation": corr, "sample_correlation": sample / np.outer(sdv, sdv), "spectrum": {"sample": lam_s, "estimate": lam_e, "mp_lower": lo, "mp_upper": hi, "noise_variance": s2, "n_above_mp": int(k)},
               "info": _public_info(est.info), "check": chk.as_dict(), "distance_from_sample": {"frobenius_relative": float(np.linalg.norm(est.cov - sample) / np.linalg.norm(sample))}}
        warnings = []
        if t <= n:
            warnings.append(f"fewer rows than assets (T = {t}, N = {n}): the sample covariance is singular; compare the spectra")
        if chk.repaired:
            warnings.append("; ".join(chk.notes))
        if d.truth is not None:
            tr = d.truth if window is None else d.truth
            out["loss_vs_truth"] = {"estimate": cc.estimation_losses(est.cov, tr), "sample": cc.estimation_losses(sample, tr) if t > n else None, "oracle_frobenius_relative": cc.oracle_frobenius(x, tr),
                                    "true_spectrum": np.sort(np.linalg.eigvalsh(tr))[::-1]}
        return self._envelope("covariance_estimate", d, out, ["The spectrum panel compares the eigenvalues of the sample covariance with those of the estimate; the grey band is the Marchenko-Pastur bulk of pure noise at the fitted noise variance."], warnings)

    def compare(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"methods", "params", "window", "step", "hold", "baseline", "perturb", "long_only", "max_dates", "level", "seed"}, "/api/covariance/compare")
        methods = _method_names(body.get("methods"), 1, 10)
        params = _params_by_method(body)
        baseline = body.get("baseline")
        if baseline is not None and not isinstance(baseline, str):
            raise ApiError("baseline must be an estimator name")
        d = self._load(body, 3)
        window = _num(body, "window", 252, 60, 2000, integer=True)
        step = _num(body, "step", 21, 5, 252, integer=True)
        hold = _num(body, "hold", step, 1, 252, integer=True)
        perturb = _num(body, "perturb", 0, 0, 6, integer=True)
        max_dates = _num(body, "max_dates", 60, 3, 200, integer=True)
        long_only = _bool(body, "long_only")
        n_dates = min(max(0, (len(d.x) - window - hold) // step + 1), max_dates)
        if n_dates < 3:
            raise ApiError(f"{len(d.x)} rows with a window of {window}, a hold of {hold} and a step of {step} give {n_dates} decision dates; at least 3 are needed")
        too_few = [m for m in methods if d.x.shape[1] < reg.SPECS[m].min_assets]
        cost = sum(COST[reg.SPECS[m].cost] for m in methods) * n_dates * (1.0 + 2.0 * perturb * 0.5) + (n_dates * 3 if long_only else 0)
        if cost > COMPARE_BUDGET:
            raise ApiError(f"that comparison would take too long (cost {cost:.0f} of {COMPARE_BUDGET:.0f}): fewer methods, fewer decision dates (max_dates {max_dates}), no bootstrap, or avoid the slow estimators (dcc_garch, glasso_stable)")
        try:
            out = cc.compare_covariance_estimators(d.x if d.part != "platform" else pd.DataFrame(d.x, columns=d.names), methods, window=window, step=step, hold=hold, params=params, true_cov=d.truth,
                                                   baseline=baseline, perturb=perturb, long_only=long_only, seed=_num(body, "seed", 0, 0, 10 ** 6, integer=True),
                                                   level=_num(body, "level", 0.95, 0.8, 0.99), data_kind=d.data_kind, max_dates=max_dates)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        out["assets"] = d.names
        if d.index is not None:
            idx = pd.DatetimeIndex(d.index)
            for s in out["series"].values():
                s["dates"] = [str(idx[i].date()) for i in s["dates"]]
        warnings = []
        if too_few:
            warnings.append(f"{', '.join(too_few)} need more assets than this universe has and could not be fitted (listed under unfitted)")
        out.pop("kind", None)
        return self._envelope("covariance_comparison", d, out, out.pop("notes", []), warnings)

    def study(self, body: dict) -> dict:
        _only(body, {"methods", "params", "n_assets", "n_obs", "n_rep", "n_factors", "tails", "nu", "factor_strength", "sparse_pairs", "seed", "baseline"}, "/api/covariance/study")
        methods = _method_names(body.get("methods"), 1, 12)
        params = _params_by_method(body)
        baseline = body.get("baseline", "sample")
        if not isinstance(baseline, str):
            raise ApiError("baseline must be an estimator name")
        n_assets = _num(body, "n_assets", 30, 5, 60, integer=True)
        n_obs = _num(body, "n_obs", 120, 40, 1500, integer=True)
        n_rep = _num(body, "n_rep", 12, 3, 60, integer=True)
        cost = sum(COST[reg.SPECS[m].cost] for m in methods) * n_rep * (n_assets / 30.0) ** 2
        if cost > COMPARE_BUDGET / 2:
            raise ApiError(f"that study would take too long (cost {cost:.0f}): fewer replications, assets or methods, or avoid the slow estimators")
        tails = str(body.get("tails", "gaussian"))
        if tails not in ("gaussian", "student"):
            raise ApiError("tails must be gaussian or student")
        sparse_pairs = _bool(body, "sparse_pairs")
        try:
            out = cc.synthetic_study(methods, n_assets, n_obs, n_rep, _num(body, "n_factors", 3, 1, 8, integer=True), tails, _num(body, "nu", 5.0, 2.5, 100.0), _num(body, "factor_strength", 1.0, 0.2, 5.0),
                                     sparse_pairs, params, _num(body, "seed", 0, 0, 10 ** 6, integer=True), baseline)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        notes = out.pop("notes")
        return self._envelope("covariance_study", None, {**out}, notes, ["Synthetic: simulated returns with a known covariance."])

    def geometry(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"methods", "params", "window", "between", "points"}, "/api/covariance/geometry")
        methods = _method_names(body.get("methods"), 2, 8)
        params = _params_by_method(body) or {}
        d = self._load(body, 3)
        window = _num(body, "window", None, 40, MAX_ROWS, integer=True)
        x = d.x[-window:] if window else d.x
        mats, used, failed = [], [], {}
        for m in methods:
            try:
                e, _ = reg.estimate(m, x, params.get(m))
                mats.append(e.cov)
                used.append(m)
            except (ValueError, np.linalg.LinAlgError) as error:
                failed[m] = str(error)
        if len(mats) < 2:
            raise ApiError("fewer than two estimators could be fitted: " + "; ".join(f"{k}: {v}" for k, v in failed.items()))
        k = len(mats)
        air = np.array([[spd.airm_distance(mats[i], mats[j]) for j in range(k)] for i in range(k)])
        led = np.array([[spd.log_euclidean_distance(mats[i], mats[j]) for j in range(k)] for i in range(k)])
        mean_a = spd.frechet_mean(mats)
        mean_l = spd.frechet_mean(mats, metric="log_euclidean")
        between = body.get("between") or [used[0], used[1]]
        if not isinstance(between, list) or len(between) != 2 or any(b not in used for b in between):
            raise ApiError("between must name two of the fitted estimators")
        a, b = mats[used.index(between[0])], mats[used.index(between[1])]
        pts = _num(body, "points", 9, 3, 25, integer=True)
        out = {"methods": used, "failed": failed, "affine_invariant_distance": air, "log_euclidean_distance": led, "frechet_mean_affine_invariant": {"condition": float(np.linalg.cond(mean_a["mean"])), "iterations": mean_a["iterations"],
               "gradient_norm": mean_a["gradient_norm"], "converged": mean_a["converged"], "logdet": float(np.linalg.slogdet(mean_a["mean"])[1])}, "frechet_mean_log_euclidean": {"condition": float(np.linalg.cond(mean_l["mean"])),
               "logdet": float(np.linalg.slogdet(mean_l["mean"])[1])}, "geodesic": {"between": between, **{k2: v for k2, v in spd.interpolation_summary(a, b, pts, "affine_invariant").items() if k2 != "metric"}},
               "units": "dimensionless distances between covariance matrices of per-day returns", "assets": d.names}
        return self._envelope("covariance_geometry", d, out, ["The affine-invariant distance is the square root of the sum of squared log generalised eigenvalues of the pair; it does not depend on the units of the assets.",
                                                           "On the geodesic the log-determinant is linear in the parameter; along the straight line between the matrices it is above that line (the chord swells the volume)."])

    def mixture(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"probabilities", "transition", "window", "kind"}, "/api/covariance/mixture")
        d = self._load(body, 2)
        p = body.get("probabilities")
        if not isinstance(p, list) or len(p) != len(d.x):
            raise ApiError(f"probabilities must be a list with one row of regime probabilities per return row ({len(d.x)} rows): filtered, not smoothed, so that nothing after a date informs that date")
        try:
            pa = np.array([[float(v) for v in r] for r in p], dtype=float)
        except (TypeError, ValueError):
            raise ApiError("probabilities must be rows of numbers") from None
        if pa.ndim != 2 or pa.shape[1] < 2 or pa.shape[1] > 6 or np.any(pa < 0) or not np.all(np.isfinite(pa)):
            raise ApiError("probabilities need 2 to 6 non-negative columns")
        kind = str(body.get("kind", "arithmetic"))
        window = _num(body, "window", None, 40, MAX_ROWS, integer=True)
        try:
            est = ca.regime_mixture_forecast(d.x, pa, transition=None if body.get("transition") is None else np.array(body["transition"], dtype=float), kind=kind, window=window)
            others = {k2: ca.regime_mixture_covariance(est.info["regime_covariances"], est.info["probabilities"], kind=k2).cov for k2 in ("arithmetic", "log_euclidean", "affine_invariant")}
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        cov = est.cov
        out = {"assets": d.names, "kind": kind, "probabilities_used": est.info["probabilities"], "regime_covariances": est.info["regime_covariances"], "regime_effective_sizes": est.info["regime_effective_sizes"], "covariance": cov,
               "alternatives": {k2: {"logdet": float(np.linalg.slogdet(v)[1]), "condition": float(np.linalg.cond(v))} for k2, v in others.items()}, "units": "per day",
               "distances": {"regime_to_mixture_affine_invariant": [spd.airm_distance(c, cov) for c in est.info["regime_covariances"]]}}
        return self._envelope("covariance_mixture", d, out, ["The regime probabilities are an input: this card does not estimate regimes. Use FILTERED probabilities; smoothed ones look ahead and would leak the future into the covariance."])

    def dependence(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"pair", "window", "step", "q", "min_train", "refit_every", "evaluate"}, "/api/covariance/dependence")
        d = self._load(body, 2)
        pair = body.get("pair") or d.names[:2]
        if not isinstance(pair, list) or len(pair) != 2 or any(p not in d.names for p in pair) or pair[0] == pair[1]:
            raise ApiError(f"pair must name two different assets among {d.names}")
        x = d.x[:, [d.names.index(pair[0]), d.names.index(pair[1])]]
        t = len(x)
        window = _num(body, "window", 500, 100, 2000, integer=True)
        step = _num(body, "step", 63, 10, 252, integer=True)
        q = _num(body, "q", 0.05, 0.01, 0.2)
        if t < window + 50:
            raise ApiError(f"{t} rows are too few for a window of {window}")
        from ..probability import dynamic_copula as dcp

        try:
            roll = dcp.rolling_dependence(x, window, step, q, fit_student=True)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        idx = pd.DatetimeIndex(d.index) if d.index is not None else None
        label = (lambda i: str(idx[int(i)].date())) if idx is not None else (lambda i: int(i))
        out = {"pair": pair, "n_obs": int(t), "rolling": {"dates": [label(i) for i in roll["index"]], **{k: roll[k] for k in ("rho", "kendall_tau", "lower_tail", "upper_tail", "student_df", "student_tail")}, "q": q, "window": window, "note": roll["note"]}}
        warnings = []
        min_train = _num(body, "min_train", 750, 300, 3000, integer=True)
        if _bool(body, "evaluate", True):
            if t <= min_train + 150:
                warnings.append(f"{t} rows are too few to evaluate dynamic copulas out of sample (min_train {min_train}); only the rolling dependence is shown")
            else:
                try:
                    refit = _num(body, "refit_every", 126, 21, 504, integer=True)
                    path = dcp.dcc_copula_path(x, "student", min_train=min_train, refit_every=refit)
                    ev = dcp.evaluate_dependence_models(x, min_train=min_train, refit_every=refit)
                except (ValueError, np.linalg.LinAlgError) as error:
                    raise ApiError(str(error)) from None
                ok = np.isfinite(path["rho"])
                out["dcc"] = {"dates": [label(i) for i in np.flatnonzero(ok)], "rho": path["rho"][ok], "tail": path["tail"][ok], "blocks": path["blocks"], "approximation": path["approximation"]}
                out["evaluation"] = ev
        return self._envelope("covariance_dependence", d, out, ["Empirical tail dependence at level q is a finite-level estimate from about q x window points; the Student value is the limit implied by a fitted copula.",
                                                              "The dynamic copula uses scores from the empirical distribution of the PREVIOUS rows and parameters fitted before each block: nothing after a date informs that date."], warnings)

    def realised(self, body: dict) -> dict:
        _only(body, {"returns", "simulate", "n", "noise_sd", "seed", "sparse_step", "bandwidth", "kernel", "n_days", "correlation", "daily_vol"}, "/api/covariance/realised")
        kernel = str(body.get("kernel", "parzen"))
        if kernel not in cr.KERNELS:
            raise ApiError(f"kernel must be one of {list(cr.KERNELS)}")
        sim_note = None
        truth = None
        if _bool(body, "simulate"):
            n = _num(body, "n", 23400, 500, MAX_INTRADAY, integer=True)
            vol = _num(body, "daily_vol", 0.01, 0.001, 0.1)
            rho = _num(body, "correlation", 0.5, -0.9, 0.95)
            noise = _num(body, "noise_sd", 2e-4, 0.0, 0.01)
            days = _num(body, "n_days", 1, 1, 20, integer=True)
            if n * days > MAX_INTRADAY * 2:
                raise ApiError("too many simulated returns; fewer days or fewer ticks")
            truth = np.array([[1.0, rho], [rho, 1.0]]) * vol ** 2
            sim = cr.simulate_noisy_prices(n, truth, noise, seed=_num(body, "seed", 0, 0, 10 ** 6, integer=True), n_days=days)
            xs = [cr.returns_from_prices(o, jitter=2) for o in sim["observed"]]
            dense = [np.diff(o, axis=0) for o in sim["observed"]]
            part = "simulated"
            desc = f"SIMULATED: {days} day(s) of {n} ticks of two assets, daily volatility {vol:g}, correlation {rho:g}, iid noise sd {noise:g}"
            sim_note = "synthetic data: the truth is known and shown"
        else:
            raw = body.get("returns")
            if not isinstance(raw, list):
                raise ApiError("returns must be a list of rows of intraday returns (synchronised, one row per interval)")
            if len(raw) > MAX_INTRADAY:
                raise ApiError(f"at most {MAX_INTRADAY} intraday returns")
            try:
                a = np.array([[float(v) for v in (r if isinstance(r, list) else [r])] for r in raw], dtype=float)
                cr.require_intraday(a, 60)
            except ValueError as error:
                raise ApiError(str(error)) from None
            if a.shape[1] > 6:
                raise ApiError("at most 6 assets")
            xs, dense, part, desc = [a], [a], "user_file", f"your {a.shape[0]} intraday returns x {a.shape[1]} assets"
        sparse = _num(body, "sparse_step", 300, 1, 5000, integer=True)
        rows = []
        for x, dn in zip(xs, dense):
            step = int(min(sparse, max(len(dn) // 4, 1)))
            rk = cr.realised_kernel(x, bandwidth=_num(body, "bandwidth", None, 0, 20000, integer=True), kernel=kernel)
            rows.append({"realised_covariance_dense": cr.realised_covariance(dn), "realised_covariance_sparse": cr.realised_covariance(dn, step=step, subsample=False), "realised_covariance_subsampled": cr.realised_covariance(dn, step=step, subsample=True),
                         "realised_kernel": rk["covariance"], "bandwidth": rk["bandwidth"], "min_eigenvalue_kernel": rk["min_eigenvalue"], "sparse_step": step, "n_returns": int(len(dn))})
        out = {"kernel": kernel, "days": rows, "mean": {k: np.mean([r[k] for r in rows], axis=0) for k in ("realised_covariance_dense", "realised_covariance_sparse", "realised_covariance_subsampled", "realised_kernel")},
               "bandwidth_details": cr.choose_bandwidth(xs[0], kernel=kernel), "truth": truth, "units": "per interval of the supplied sample (per day for a daily sample)"}
        data = Data(np.zeros((1, 1)), [], part, desc)
        notes = ["Realised variance on the finest grid is biased upward by 2 n omega^2 under iid microstructure noise; the kernel removes most of it.",
                 "Daily OHLCV cannot support these estimators; the platform holds no intraday data, so no empirical validation is claimed."]
        if sim_note:
            notes.append(sim_note)
        return self._envelope("covariance_realised", data, out, notes)


def _public_info(info: dict) -> dict:
    """The scalar and short-vector diagnostics of an estimate, JSON-safe; big arrays (precision, draws, matrices) are left out."""
    out = {}
    for k, v in info.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[k] = v
        elif isinstance(v, (np.floating, np.integer, np.bool_)):
            out[k] = v.item()
        elif isinstance(v, np.ndarray) and v.ndim == 1 and v.size <= 200:
            out[k] = v
        elif isinstance(v, (list, tuple)) and len(v) <= 50 and all(isinstance(e, (int, float, str, bool, type(None))) for e in v):
            out[k] = list(v)
    return out
