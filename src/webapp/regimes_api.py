"""The Bayesian regimes endpoints (``src/models/regime_bayes.py``, ``regime_hmm.py``, ``regime_smc.py``, ``regime_breaks.py``, ``regime_policy.py``, ``regime_sim.py``).

``GET  /api/regimes/bayes/catalog``       methods with assumptions, references and size limits; the offline tickers; defaults
``POST /api/regimes/bayes/bocpd``         Bayesian online changepoint detection (Gaussian / Student-t / multivariate-t predictive; constant, Weibull or learned hazard): **filtered**
``POST /api/regimes/bayes/hmm``           HMM, sticky HMM, hidden semi-Markov, time-varying-transition HMM: **filtered and smoothed**, each labelled; durations; uncertainty
``POST /api/regimes/bayes/hierarchical``  sticky HDP-HMM (weak limit) Gibbs sampler: **smoothed** posterior summaries
``POST /api/regimes/bayes/switching``     Gaussian switching local-level filters GPB1 / GPB2 (Kim) / IMM: **filtered**
``POST /api/regimes/bayes/smc``           bootstrap / auxiliary particle filter for stochastic volatility, optionally with regimes: **filtered**
``POST /api/regimes/bayes/breaks``        Chow, sup-F (simulated critical value), OLS-CUSUM, Page CUSUM, Bai-Perron dynamic programming (retrospective, except Page which is online)
``POST /api/regimes/bayes/policy``        retraining / risk-scale / execution-urgency *recommendations* from filtered evidence (no profit claim)
``POST /api/regimes/bayes/simulate``      studies on simulated data with known truth: detection, hazard recovery, HMM/HSMM recovery, calibration, smoothing bias (synthetic)
``POST /api/regimes/bayes/illustration``  a historical illustration on an offline daily price file: detectors' output only, nothing scored

A series comes from ``values`` (a list), a saved ``experiment`` (with ``segment`` train or validation: the protected test/forward segments are read only through an evaluation plan) or an offline
``ticker`` from the platform's price store (nothing is fetched). Every probability in a payload carries ``probability_kind`` (``filtered`` or ``smoothed``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..assets import common
from ..models import regime_bayes as rb
from ..models import regime_breaks as rbk
from ..models import regime_hmm as rh
from ..models import regime_policy as rp
from ..models import regime_sim as rs
from ..models import regime_smc as smc
from .api import ApiError
from .typed import only as _only
from .typed import boolean as _bool
from .payload import clean
from src.utils.timeparse import as_timestamp, utc_clock_timestamp

SEGMENTS = ("train", "validation")
LIMITS = {"bocpd": 5000, "hmm": 2000, "hsmm_cells": 120000, "tvtp": 2000, "hierarchical": 500, "switching": 2000, "smc": 3000, "smc_n": 5000, "breaks": 3000, "policy": 3000, "illustration": 7000}
SIM_LIMITS = {"detection": (4, 30), "hazard": (2, 6), "hmm_recovery": (2, 3), "calibration": (2, 6), "smoothing_bias": (10, 100)}
THIN = 1500                                                                       # most points returned for a chart


MAX_ABS = 1e100                                                                    # larger observations would overflow the squares in every likelihood


def _scalar(raw, label):
    """A JSON number, strictly: booleans and numeric strings are refused (float(True) and float('100') would be silently accepted)."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ApiError(f"{label} must be a number")
    try:
        v = float(raw)
    except OverflowError:
        raise ApiError(f"{label} is too large") from None
    if not np.isfinite(v):
        raise ApiError(f"{label} contains a missing or infinite value; it must be finite")
    return v


def _num(body, key, default, lo, hi, label=None):
    v = _scalar(body.get(key, default), label or key)
    if not lo <= v <= hi:
        raise ApiError(f"{label or key} must be between {lo:g} and {hi:g}")
    return v


def _int(body, key, default, lo, hi):
    raw = body.get(key, default)
    v = _num(body, key, default, lo, hi)
    if isinstance(raw, float) and not raw.is_integer():
        raise ApiError(f"{key} must be a whole number")
    return int(v)


def _array(raw, label, ndim=1):
    """A finite float array from nested JSON lists: numbers only (no booleans, no strings), each below MAX_ABS in magnitude."""
    def walk(v, depth):
        if depth == 0:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ApiError(f"{label} must contain only numbers")
            return _scalar(v, label)
        if not isinstance(v, list):
            raise ApiError(f"{label} must be a {'list of numbers' if ndim == 1 else 'list of rows of numbers'}")
        return [walk(u, depth - 1) for u in v]
    try:
        a = np.array(walk(raw, ndim), float)
    except ApiError:
        raise
    except ValueError:
        raise ApiError(f"{label} must be a list of equal-length rows of numbers") from None
    if a.size == 0:
        raise ApiError(f"{label} is empty")
    if ndim == 2 and (a.ndim != 2):
        raise ApiError(f"{label} must be a list of equal-length rows of numbers")
    if np.abs(a).max(initial=0.0) > MAX_ABS:
        raise ApiError(f"{label} contains a value larger than {MAX_ABS:g} in magnitude (squares would overflow)")
    return a


def _date(body, key):
    v = body.get(key)
    if v in (None, ""):
        return None
    if not isinstance(v, str):
        raise ApiError(f"{key} must be a date string such as 2020-01-31")
    try:
        return str(utc_clock_timestamp(v, key, ValueError).date())
    except (ValueError, OverflowError):
        raise ApiError(f"{key} must be a date such as 2020-01-31") from None


def _choice(body, key, default, options):
    v = body.get(key, default)
    if not isinstance(v, str) or v not in options:
        raise ApiError(f"{key} must be one of {list(options)}")
    return v


def _stride(n: int) -> int:
    return max(1, int(np.ceil(n / THIN)))


def _thin(a, stride):
    a = np.asarray(a)
    return a[::stride].tolist() if stride > 1 else a.tolist()


SOURCE_KEYS = {"values", "experiment", "segment", "column", "ticker", "start", "end", "scale_percent"}
CAL_NOTE = "The model's scale was fixed from the first {k} observations only (calibration window); rows from {k} on are real-time, rows before it used parameters that saw their own future."


def _trailing_vol(x):
    """The TVTP covariate: the 20-day trailing standard deviation known at the end of each day. The first rows use the expanding sd of the data so far (0 before two observations): strictly causal."""
    s = pd.Series(np.asarray(x, float))
    return s.rolling(20, min_periods=5).std().fillna(s.expanding(min_periods=2).std()).fillna(0.0).to_numpy()


def _calibration(body, x):
    """The first ``calibration_n`` observations fix the model's scale (level of the log-variance, noise variances, the prior of the state); later observations never change them, so rows from ``k`` on are
    real-time. Rows before ``k`` were computed with parameters that saw their future (they are in the calibration window) and are flagged."""
    T = len(x)
    k = _int(body, "calibration_n", min(60, max(20, T // 4)), 20, max(20, T // 2))
    v = float(np.var(x[:k]))
    if not v > 0:
        raise ApiError("the calibration window has no variance: lengthen calibration_n")
    return k, v


class RegimesApi:
    def __init__(self, app, ml):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/regimes/bayes/catalog": self.catalog}

    def post_routes(self) -> dict:
        p = "/api/regimes/bayes/"
        return {p + "bocpd": self.bocpd, p + "hmm": self.hmm, p + "hierarchical": self.hierarchical, p + "switching": self.switching, p + "smc": self.smc, p + "breaks": self.breaks,
                p + "policy": self.policy, p + "simulate": self.simulate, p + "illustration": self.illustration}

    # ------------------------------------------------------------------------------------------------------------------------------------ helpers
    def _experiment_returns(self, exp_id: str, segment: str, column: str) -> pd.Series:
        from .ml_api import _id

        exp_id = _id({"id": exp_id})
        if segment not in SEGMENTS:
            raise ApiError(f"segment must be one of {list(SEGMENTS)}: the test and forward segments are protected and are read only through an evaluation plan")
        if column not in ("net", "gross"):
            raise ApiError("column must be net or gross")
        try:
            ret = pd.read_parquet(self.ml.registry.root / "experiments" / exp_id / "returns.parquet")
        except Exception as error:
            raise ApiError(f"experiment {exp_id}: its returns could not be read ({error})") from None
        if "segment" not in ret.columns or column not in ret.columns:
            raise ApiError(f"experiment {exp_id} has no {column!r} returns by segment")
        s = ret.loc[ret["segment"] == segment, column].astype(float).fillna(0.0)
        if len(s) < 30:
            raise ApiError(f"experiment {exp_id} has {len(s)} day(s) in the {segment} segment; at least 30 are needed")
        return s

    def _series(self, body: dict, max_n: int, min_n: int = 60) -> dict:
        """The series of a request: ``x`` (array), ``dates`` (list or None), ``source`` (platform / user_file), a ``label`` and ``units``."""
        scale = _bool(body, "scale_percent", True)
        if body.get("experiment"):
            s = self._experiment_returns(str(body["experiment"]), str(body.get("segment", "validation")), str(body.get("column", "net")))
            x = s.to_numpy(float) * (100.0 if scale else 1.0)
            dates = [str(as_timestamp(d).date()) for d in s.index]
            label, source, units = f"saved experiment {body['experiment']}, {body.get('segment', 'validation')} segment, daily {body.get('column', 'net')} returns", "platform", "percent" if scale else "fraction"
        elif body.get("ticker"):
            try:
                r = rs.load_daily_returns(str(body["ticker"]))
            except ValueError as error:
                raise ApiError(str(error)) from None
            for key, op in (("start", lambda a, b: a >= b), ("end", lambda a, b: a <= b)):
                d = _date(body, key)
                if d:
                    r = r[op(r.index, as_timestamp(d))]
            x = r.to_numpy(float) * (100.0 if scale else 1.0)
            dates = [str(d.date()) for d in r.index]
            label, source, units = f"{body['ticker']} daily log returns from the platform's offline price store (data/raw)", "platform", "percent" if scale else "fraction"
        else:
            raw = body.get("values")
            if not isinstance(raw, list):
                raise ApiError(f"give values (a list of numbers), a saved experiment, or an offline ticker; values must be a list of {min_n} to {max_n} numbers")
            x = _array(raw, "values")
            dates, label, source, units = None, "user-supplied series", "user_file", "as supplied"
        if not np.all(np.isfinite(x)):
            raise ApiError("the series contains a missing or infinite value; remove or fill it first (dropping an observation is a choice the method cannot make for you)")
        if np.abs(x).max() > MAX_ABS:
            raise ApiError(f"the series contains a value larger than {MAX_ABS:g} in magnitude (squares would overflow)")
        if not min_n <= len(x) <= max_n:
            if len(x) > max_n and dates is not None:
                x, dates = x[-max_n:], dates[-max_n:]                       # a long saved series: the most recent window, stated in the label
                label += f" (the most recent {max_n} days)"
            else:
                raise ApiError(f"the series has {len(x)} observations; this analysis needs between {min_n} and {max_n}")
        if np.ptp(x) <= 1e-12 * max(1.0, float(np.abs(x).max())):
            raise ApiError("the series is constant: there is no variation to model, so no regime, changepoint or break can be estimated")
        return {"x": x, "dates": dates, "source": source, "label": label, "units": units}

    def _envelope(self, kind: str, data: dict, source: str, notes: list[str], label: str = "") -> dict:
        data = dict(data)
        for reserved in ("notes", "warnings", "source", "sources", "kind", "as_of"):
            if reserved in data:
                data[f"method_{reserved}"] = data.pop(reserved)
        data["source_description"] = label
        return clean(common.envelope(kind, data, {"regimes": source}, [], None, notes))

    # ------------------------------------------------------------------------------------------------------------------------------------ catalogue
    def catalog(self, q: dict) -> dict:
        _only(q, set(), "/api/regimes/bayes/catalog")
        methods = {
            "bocpd": {"title": "Bayesian online changepoint detection", "kind": "filtered", "assumptions": "within a run the observations are iid from the chosen conjugate model; a change draws fresh parameters from the prior; run lengths follow the chosen hazard (constant = geometric)",
                      "predictives": ["gaussian (known variance)", "student_t (Normal-Inverse-Gamma)", "multivariate (Normal-Inverse-Wishart)"], "hazards": ["constant", "weibull", "learned_constant", "learned_weibull"],
                      "caveat": "With a constant hazard P(run length = 0) equals the hazard exactly: read the mass on short runs instead.", "reference": "Adams and MacKay (2007), arXiv:0710.3742"},
            "hmm": {"title": "Hidden Markov / sticky HMM", "kind": "filtered and smoothed", "assumptions": "Gaussian emissions per state, first-order Markov states; the sticky prior adds kappa pseudo-counts to the self-transitions (finite-state version of Fox et al.)", "reference": "Hamilton (1989); Fox, Sudderth, Jordan and Willsky (2011)"},
            "hsmm": {"title": "Hidden semi-Markov (explicit duration)", "kind": "filtered and smoothed", "assumptions": "durations are drawn from a state-specific pmf on 1..D (tail lumped at D); jumps to a different state; first segment starts at day 1", "reference": "Yu (2010)"},
            "tvtp": {"title": "Time-varying transition probabilities", "kind": "filtered and smoothed", "assumptions": "multinomial-logit transitions driven by a covariate known at the end of the previous day (default: the trailing 20-day volatility)", "reference": "Hamilton (1989) and the regime-switching literature (no single paper is claimed for this implementation)"},
            "hierarchical": {"title": "Sticky HDP-HMM (weak limit), Gibbs", "kind": "smoothed", "assumptions": "L-state truncation, Normal-Inverse-Gamma emissions, fixed hyperparameters (alpha, kappa, gamma)", "reference": "Fox, Sudderth, Jordan and Willsky (2011)"},
            "switching": {"title": "Gaussian switching local level: GPB1, GPB2 (Kim), IMM", "kind": "filtered", "assumptions": "the exact filter has K^t components; every method here is an approximation (collapsing); the result reports which", "reference": "Kim (1994); Blom and Bar-Shalom (1988)"},
            "smc": {"title": "Particle filters", "kind": "filtered", "assumptions": "stochastic volatility y_t = exp(h_t/2) e_t, h AR(1), optionally with Markov regimes in the AR(1) parameters; Monte Carlo error is reported through ESS and repeated runs", "reference": "Gordon, Salmond and Smith (1993); Pitt and Shephard (1999); Doucet and Johansen (2011)"},
            "breaks": {"title": "Structural breaks", "kind": "retrospective (Page CUSUM: online)", "assumptions": "iid Gaussian errors for the exact sup-F critical value; mean-shift or regression with a constant; not robust to heteroskedasticity or autocorrelation", "reference": "Andrews (1993); Bai and Perron (1998, 2003); Ploberger and Kramer (1992)"},
        }
        return clean({"methods": methods, "limits": LIMITS, "simulation_limits": {k: list(v) for k, v in SIM_LIMITS.items()}, "segments": list(SEGMENTS), "tickers": rs.available_tickers(),
                      "defaults": {"hazard_mean_run": 100, "burn_in": 30, "short_run": 5, "threshold": 0.5, "states": 2},
                      "notes": ["A filtered probability uses data up to its date; a smoothed probability uses the whole sample and cannot be traded on.",
                                "Policies return recommendations with their inputs; none claims a profit improvement."]})

    # ------------------------------------------------------------------------------------------------------------------------------------ BOCPD
    def bocpd(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"model", "hazard", "mean_run", "shape", "scale", "burn_in", "short_run", "threshold", "max_run", "tickers", "matrix", "lambdas"}, "/api/regimes/bayes/bocpd")
        model = _choice(body, "model", "student_t", ("student_t", "gaussian", "multivariate"))
        hazard = _choice(body, "hazard", "constant", ("constant", "weibull", "learned_constant", "learned_weibull"))
        burn = _int(body, "burn_in", 30, 10, 500)
        short = _int(body, "short_run", 5, 0, 50)
        thr = _num(body, "threshold", 0.5, 0.05, 0.99)
        lam = _num(body, "mean_run", 100, 2, 5000, "mean_run")
        max_run = body.get("max_run")
        max_run = None if max_run in (None, "", 0) else _int(body, "max_run", 300, 20, 5000)
        if model == "multivariate":
            if body.get("matrix") is not None:
                X = _array(body["matrix"], "matrix", 2)
                dates, label, source, units = None, "user-supplied matrix", "user_file", "as supplied"
            else:
                tick = body.get("tickers")
                if not isinstance(tick, list) or not 2 <= len(tick) <= 6:
                    raise ApiError("the multivariate model needs matrix (rows of numbers) or tickers (2 to 6 offline tickers)")
                cols = []
                for t in tick:
                    if not isinstance(t, str):
                        raise ApiError("tickers must be a list of strings")
                    try:
                        cols.append(rs.load_daily_returns(t))
                    except ValueError as error:
                        raise ApiError(str(error)) from None
                df = pd.concat(cols, axis=1, join="inner").dropna()
                df.columns = [str(t) for t in tick]
                for key, op in (("start", lambda a, b: a >= b), ("end", lambda a, b: a <= b)):
                    d = _date(body, key)
                    if d:
                        df = df[op(df.index, as_timestamp(d))]
                X = df.to_numpy(float) * 100.0
                dates = [str(d.date()) for d in df.index]
                label, source, units = f"daily log returns of {', '.join(map(str, tick))} from the offline price store", "platform", "percent"
            if X.ndim != 2 or not 2 <= X.shape[1] <= 6 or not np.isfinite(X).all():
                raise ApiError("the multivariate series must be finite with 2 to 6 columns")
            if len(X) > 3000:
                X = X[-3000:]
                dates = None if dates is None else dates[-3000:]
            if len(X) < burn + 30:
                raise ApiError("the series is too short for the burn-in sample")
            x = X
        else:
            s = self._series(body, LIMITS["bocpd"], burn + 30)
            x, dates, source, label, units = s["x"], s["dates"], s["source"], s["label"], s["units"]
        T = len(x)
        head = x[:burn]
        try:
            m0 = rb.prior_from_sample(head, model)
            factory = m0.clone
            if hazard == "constant":
                hz = rb.ConstantHazard(lam)
            elif hazard == "weibull":
                hz = rb.WeibullHazard(_num(body, "shape", 1.5, 0.2, 10), _num(body, "scale", lam, 1, 5000))
            else:
                hz = None
            learning = None
            tail = x[burn:]
            if hz is None:
                if len(tail) > 1500:
                    raise ApiError("learning the hazard is limited to 1500 observations after the burn-in sample")
                if hazard == "learned_constant":
                    grid = body.get("lambdas") or [10, 20, 40, 80, 160, 320, 640]
                    if not isinstance(grid, list) or not 2 <= len(grid) <= 10:
                        raise ApiError("lambdas must list 2 to 10 mean run lengths")
                    grid = [_scalar(g, "lambdas") for g in grid]
                    if min(grid) < 1 or max(grid) > 1e6:
                        raise ApiError("lambdas must be between 1 and 1e6")
                    res = rb.learn_constant_hazard(tail, factory, grid, short=short, max_run=max_run)
                else:
                    res = rb.learn_weibull_hazard(tail, factory, shapes=(0.7, 1.0, 1.5, 2.5), scales=(25, 60, 150), short=short, max_run=max_run)
                learning = {"grid": res.grid, "log_marginal": res.log_marginal.tolist(), "weights_final": res.weights_final.tolist(), "best": res.best,
                            "note": "the hazard is learned online: every plotted quantity (change probability, short-run mass, expected and most probable run length, the heat map, the marginal likelihood) is the average over the grid with weights P(hazard | data up to t), so each row is filtered. Only 'best' and the 'Log marginal likelihood' column of the table are hindsight (whole-sample)."}
            else:
                out = rb.run_bocpd(tail, factory(), hz, max_run=max_run, short_runs=(0, short), keep="binned")
        except ValueError as error:
            raise ApiError(str(error)) from None
        except FloatingPointError as error:
            raise ApiError(str(error)) from None
        if learning is not None:
            mass, cpp, erl, maprl = res.posterior_short_mass, res.posterior_cp_prob, res.posterior_expected_run_length, res.posterior_map_run_length
            heat, edges, logm, pruned = res.binned, res.bin_edges, res.mixture_log_marginal, res.pruned_mass
            hazard_d = {"family": "learned (grid average)", "grid_size": len(res.grid), "informative_change_probability": True}
            model_d = factory().describe()
        else:
            mass, cpp, erl, maprl = out.short_mass[short], out.cp_prob, out.expected_run_length, out.map_run_length
            heat, edges, logm, pruned, hazard_d, model_d = out.binned, out.bin_edges, out.log_marginal, out.truncated_mass, out.hazard, out.model
        warm = np.array(mass, float)
        warm[: short + 1] = 0.0                                                        # the first observations of any recursion trivially have short runs: not an alarm
        alarms = rb.alarm_times(warm, thr, min_gap=max(5, short))
        d2 = dates[burn:] if dates else None
        stride = _stride(len(mass))
        rec = rp.retrain_signal(mass[: len(mass)], threshold=thr).to_dict()
        hstride = _stride(len(heat))
        data = {"probability_kind": "filtered", "model": model_d, "hazard": hazard_d, "n": T, "start": burn, "stride": stride, "units": units,
                "dates": None if d2 is None else _thin(d2, stride), "index": _thin(np.arange(burn, T), stride),
                "change_probability": _thin(cpp, stride), "short_run_mass": _thin(mass, stride), "short_run": short, "expected_run_length": _thin(erl, stride), "map_run_length": _thin(maprl, stride),
                "series": _thin(x[burn:] if x.ndim == 1 else np.linalg.norm(x[burn:], axis=1), stride), "alarms": [{"index": int(burn + a), "date": None if d2 is None else d2[a]} for a in alarms], "threshold": thr,
                "heatmap": {"bin_edges": list(edges), "rows": _thin(heat, hstride), "row_stride": hstride, "dates": None if d2 is None else _thin(d2, hstride), "note": "rows: filtered run-length posterior mass in the run-length bins (columns)"},
                "log_marginal_likelihood": logm, "pruned_mass": pruned, "hazard_learning": learning, "retrain_recommendation": rec,
                "informative_change_probability": bool(hazard_d.get("informative_change_probability")),
                "reading": ("With a constant hazard P(run length = 0) is the hazard itself (uninformative); the mass on runs of at most %d observations is what moves when the data stop looking like the current regime." % short)
                           if not hazard_d.get("informative_change_probability") else "With a learned or run-length dependent hazard P(run length = 0) varies with the evidence and with the age of the run."}
        return self._envelope("regimes_bocpd", data, source, ["Filtered: every value uses data up to its date and a prior fixed from the burn-in sample only."], label)

    # ------------------------------------------------------------------------------------------------------------------------------------ HMM family
    def hmm(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"model", "n_states", "kappa", "max_duration", "fit_fraction", "seed", "covariate", "ridge"}, "/api/regimes/bayes/hmm")
        model = _choice(body, "model", "hmm", ("hmm", "sticky", "hsmm", "tvtp"))
        K = _int(body, "n_states", 2, 2, 3)
        frac = _num(body, "fit_fraction", 1.0, 0.3, 1.0)
        kappa = _num(body, "kappa", 0.0 if model == "hmm" else 20.0, 0, 5000)
        D = _int(body, "max_duration", 40, 5, 80)
        seed = _int(body, "seed", 0, 0, 10 ** 6)
        cap = LIMITS["tvtp"] if model == "tvtp" else LIMITS["hmm"]
        s = self._series(body, cap, 120)
        x, dates = s["x"], s["dates"]
        T = len(x)
        if model == "hsmm" and K * D * T > LIMITS["hsmm_cells"]:
            raise ApiError(f"states x max_duration x observations = {K * D * T} exceeds {LIMITS['hsmm_cells']}: shorten the series or the maximum duration")
        k = int(T * frac)
        if k < 100:
            raise ApiError("the fitting window has fewer than 100 observations")
        try:
            if model in ("hmm", "sticky"):
                res = rh.fit_sticky_hmm(x[:k], K, kappa=kappa if model == "sticky" else 0.0, seed=seed, n_init=3)
                fit = res.fit
                filt = rh.filter_hmm(x, fit)
                sm = rh.smooth_hmm(x, fit)
                filtered, smoothed, p_change, loglik = filt["probs"], sm["probs"], filt["p_change"], filt["loglik"]
                params = {"means": fit.means.ravel().tolist(), "sigma": np.sqrt(fit.covars.reshape(K, -1)[:, 0]).tolist(), "transition": fit.transmat.tolist(), "stay": np.diag(fit.transmat).tolist(),
                          "stationary": fit.stationary().tolist(), "kappa": kappa if model == "sticky" else 0.0, "fit_loglik": fit.loglik, "converged": bool(fit.converged)}
                dur_model = None
            elif model == "hsmm":
                fit = rh.fit_hsmm(x[:k], K, D, n_iter=40, seed=seed)
                post = rh.hsmm_posteriors(x, fit)
                filtered, smoothed, p_change, loglik = post["filtered"], post["smoothed"], post["p_new_segment"], post["loglik"]
                params = {"means": fit.mu.ravel().tolist(), "sigma": np.sqrt(fit.cov.reshape(K, -1)[:, 0]).tolist(), "jump_matrix": fit.A.tolist(), "mean_durations": fit.mean_durations().tolist(), "max_duration": D,
                          "fit_loglik": fit.loglik, "duration_note": "the pmf is lumped at the maximum duration, so the mean is a lower bound when mass sits at D"}
                dur_model = rh.hsmm_duration_summary(fit)
            else:
                cov = body.get("covariate", "trailing_vol")
                if cov != "trailing_vol":
                    raise ApiError("covariate must be 'trailing_vol' (the 20-day trailing volatility, known at the end of the previous day)")
                z = _trailing_vol(x)
                fit = rh.fit_tvtp(x[:k], z[:k], K, ridge=_num(body, "ridge", 0.01, 0, 1000), seed=seed)
                filt = rh.filter_tvtp(x, z, fit)
                # smoothed under the same time-varying transitions
                A = filt["transition"]
                lb = rh._emission(x[:, None], fit.mu, fit.cov)
                smoothed = rh.forward_backward(lb, fit.pi, A, want_xi=False)["gamma"]
                filtered, p_change, loglik = filt["probs"], filt["p_change"], filt["loglik"]
                params = {"means": fit.mu.ravel().tolist(), "sigma": np.sqrt(fit.cov.reshape(K, -1)[:, 0]).tolist(), "transition_coefficients": fit.theta.tolist(), "covariate": "trailing 20-day volatility (standardised on the fitting window)",
                          "fit_loglik": fit.loglik, "ridge": fit.ridge}
                dur_model = None
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            raise ApiError(f"the model could not be fitted: {error}") from None
        parameters = "estimated_before" if frac < 1.0 else "estimated_full_sample"
        names = ["calm", "stressed"] if K == 2 else ["calm", "middle", "stressed"]
        fpath = rh.regime_path(filtered, "filtered", parameters, names, source="historical" if s["source"] == "platform" else "user_file")
        stride = _stride(T)
        lab_f, lab_s = filtered.argmax(1), smoothed.argmax(1)
        dur = {"filtered_labels": rh.duration_summary(lab_f[k:] if frac < 1.0 else lab_f, K), "smoothed_labels": rh.duration_summary(lab_s, K), "model": dur_model}
        unc = rp.regime_uncertainty(filtered)
        data = {"model": model, "n": T, "n_states": K, "names": names, "units": s["units"], "stride": stride, "dates": None if dates is None else _thin(dates, stride), "series": _thin(x, stride),
                "fit_window": {"first": 0, "last": k - 1, "fraction": frac, "out_of_sample_from": k if frac < 1.0 else None},
                "filtered": {"probability_kind": "filtered", "parameters": parameters, "realtime": False, "realtime_status": "partial: only the rows from realtime_from on" if frac < 1.0 else "none: the parameters were fitted on the whole series", "realtime_from": k if frac < 1.0 else None, "rows_before_realtime_from_are_realtime": False, "probabilities": _thin(filtered, stride), "p_change": _thin(np.nan_to_num(p_change, nan=0.0), stride),
                             "entropy": _thin(unc["normalised_entropy"], stride), "note": ("real-time (tradable) only for rows from realtime_from on: the rows before it lie in the fitting window and were filtered with parameters fitted on their own future (not tradable)" if frac < 1.0 else "causal, but the parameters were fitted on the whole sample (parameter look-ahead): not tradable as it stands")},
                "smoothed": {"probability_kind": "smoothed", "parameters": parameters, "realtime": False, "probabilities": _thin(smoothed, stride), "note": "retrospective: each row uses the whole sample, including later days; shown for comparison only"},
                "agreement_filtered_smoothed": float(np.mean(lab_f == lab_s)), "parameters_fitted": params, "loglik": loglik, "durations": dur,
                "mean_entropy_filtered": float(unc["normalised_entropy"].mean()), "uncertain_share": float(np.mean(unc["max_prob"] < 0.6)),
                "handoff_path": self._handoff_path(filtered, dates, s["source"], frac, k, K)}
        return self._envelope("regimes_hmm", data, s["source"], ["Filtered and smoothed probabilities are returned side by side and labelled; only the filtered ones from the out-of-sample start are real-time."], s["label"])

    @staticmethod
    def _handoff_path(filtered, dates, source: str, frac: float, k: int, K: int) -> dict:
        """The filtered probability path another workspace may use (``regime_to_pfe``, ``regime_to_alpha``): only the REAL-TIME rows (after the fitting window, ``fit_fraction < 1``), unthinned and dated, from a platform
        series. A model fitted on the whole series (parameter look-ahead), an undated or typed series and smoothed probabilities are never offered, with the reason."""
        if source != "platform" or dates is None:
            return {"available": False, "reason": "the path is offered only for a platform series with dates: a typed series has no calendar the receiver could check the path against"}
        if frac >= 1.0:
            return {"available": False, "reason": "the model was fitted on the whole series, so every filtered probability uses parameters estimated on its own future (not tradable): set fit_fraction below 1 to hand over the rows after the fitting window"}
        T = len(dates)
        rows = list(range(max(k, T - 600), T))
        if len(rows) < 60:
            return {"available": False, "reason": f"only {len(rows)} real-time rows follow the fitting window; the receivers need at least 60"}
        text = ";".join(f"{dates[i]}:" + "|".join(f"{float(v):.6f}" for v in filtered[i]) for i in rows)
        return {"available": True, "kind": "filtered_realtime", "text": text, "rows": len(rows), "first": dates[rows[0]], "last": dates[rows[-1]], "n_states": int(K),
                "note": "filtered probabilities of the rows after the fitting window: each uses data up to its own date and parameters fitted before the first of these rows"}

    def hierarchical(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"L", "alpha", "kappa", "gamma", "n_iter", "burn", "seed"}, "/api/regimes/bayes/hierarchical")
        s = self._series(body, LIMITS["hierarchical"], 60)
        n_iter = _int(body, "n_iter", 250, 60, 400)
        burn = _int(body, "burn", int(0.4 * n_iter), 10, 300)                                  # default: the first 40% of the iterations are burn-in
        if burn >= n_iter:
            raise ApiError("burn must be smaller than n_iter")
        try:
            g = rh.sticky_hdp_hmm_gibbs(s["x"], _int(body, "L", 4, 2, 6), alpha=_num(body, "alpha", 5.0, 0.1, 100), kappa=_num(body, "kappa", 20.0, 0, 1000), gamma=_num(body, "gamma", 2.0, 0.1, 100),
                                        n_iter=n_iter, burn=burn, seed=_int(body, "seed", 0, 0, 10 ** 6))
        except ValueError as error:
            raise ApiError(str(error)) from None
        stride = _stride(len(s["x"]))
        q = lambda a: np.nanpercentile(a, [5, 50, 95], axis=0).tolist() if np.isfinite(a).any() else None
        data = {"probability_kind": "smoothed", "L": g.L, "n_draws": g.n_draws, "n": len(s["x"]), "stride": stride, "dates": None if s["dates"] is None else _thin(s["dates"], stride), "series": _thin(s["x"], stride),
                "probability_by_variance_rank": _thin(g.prob_by_rank, stride), "probability_other_states": _thin(g.prob_other, stride), "change_probability": _thin(g.change_prob, stride), "n_active_states": {str(k): v for k, v in g.n_active.items()},
                "mean_self_transition": {"mean": float(np.nanmean(g.persistence)), "q05_q95": np.nanpercentile(g.persistence, [5, 95]).tolist()},
                "sigma_by_rank_q05_q50_q95": [q(g.sigma_by_rank[:, r]) for r in range(g.L)], "mu_by_rank_q05_q50_q95": [q(g.mu_by_rank[:, r]) for r in range(g.L)], "settings": g.settings,
                "note": "smoothed: the posterior conditions on the whole sample. Hyperparameters are fixed. States are ranked by variance within each draw (label switching is removed by construction)."}
        return self._envelope("regimes_hierarchical", data, s["source"], ["Posterior summaries are smoothed, never real-time."], s["label"])

    def switching(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"q_low", "q_high", "r", "stay_low", "stay_high", "method", "phi", "calibration_n"}, "/api/regimes/bayes/switching")
        s = self._series(body, LIMITS["switching"], 60)
        x = s["x"]
        k, v = _calibration(body, x)
        phi = _num(body, "phi", 1.0, 0.0, 1.0)
        q = [_num(body, "q_low", 0.01, 1e-6, 10) * v, _num(body, "q_high", 0.5, 1e-6, 10) * v]
        r = _num(body, "r", 0.5, 1e-6, 10) * v
        sl, sh = _num(body, "stay_low", 0.97, 0.5, 0.9999), _num(body, "stay_high", 0.9, 0.5, 0.9999)
        model = rh.SwitchingSSM(np.full((2, 1, 1), phi), np.array(q).reshape(2, 1, 1), np.ones((2, 1, 1)), np.full((2, 1, 1), r), np.array([[sl, 1 - sl], [1 - sh, sh]]), np.array([0.5, 0.5]),
                                np.array([float(np.mean(x[:k]))]), np.array([[v]]))
        methods = {}
        for m in ("gpb1", "gpb2", "imm"):
            try:
                methods[m] = rh.switching_filter(x, model, m)
            except (ValueError, np.linalg.LinAlgError) as error:
                raise ApiError(str(error)) from None
        pick = _choice(body, "method", "gpb2", ("gpb1", "gpb2", "imm"))
        stride = _stride(len(x))
        o = methods[pick]
        data = {"probability_kind": "filtered", "method": pick, "approximation": o["approximation"], "n": len(x), "stride": stride, "dates": None if s["dates"] is None else _thin(s["dates"], stride),
                "series": _thin(x, stride), "high_state_probability": _thin(o["probs"][:, 1], stride), "state_mean": _thin(o["state_mean"][:, 0], stride),
                "loglik_by_method": {m: methods[m]["loglik"] for m in methods}, "max_probability_difference_vs_gpb2": {m: float(np.abs(methods[m]["probs"] - methods["gpb2"]["probs"]).max()) for m in methods},
                "calibration": {"first": 0, "last": k - 1, "realtime_from": k, "note": CAL_NOTE.format(k=k)}, "model": {"state_noise_variance": q, "observation_noise_variance": r, "ar_coefficient": phi, "stay": [sl, sh], "note": "x_t = phi x_{t-1} + w_t (variance q_s), y_t = x_t + v_t (variance r): the regime switches the state noise. Parameters are those you set, scaled by the series variance; they are not estimated."}}
        return self._envelope("regimes_switching", data, s["source"], ["Filtered approximations of an exact filter with K^t components; the three methods are shown against each other."], s["label"])

    # ------------------------------------------------------------------------------------------------------------------------------------ SMC
    def smc(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"model", "method", "n_particles", "scheme", "ess_threshold", "seed", "phi", "sigma", "repeats", "calibration_n", "log_variance"}, "/api/regimes/bayes/smc")
        model = _choice(body, "model", "sv", ("sv", "regime_sv"))
        method = _choice(body, "method", "bootstrap", ("bootstrap", "auxiliary"))
        scheme = _choice(body, "scheme", "systematic", ("systematic", "stratified", "residual", "multinomial"))
        N = _int(body, "n_particles", 1000, 50, LIMITS["smc_n"])
        thr = _num(body, "ess_threshold", 0.5, 0.0, 1.0)
        reps = _int(body, "repeats", 1, 1, 5)
        s = self._series(body, LIMITS["smc"], 60)
        x = s["x"]
        k, v = _calibration(body, x)
        if N * len(x) * reps > 6_000_000:
            raise ApiError("n_particles x observations x repeats is limited to 6 million")
        mu0 = _num(body, "log_variance", float(np.log(v)), -700, 700) if "log_variance" in body else float(np.log(v))
        phi = _num(body, "phi", 0.95, 0.0, 0.999)
        sig = _num(body, "sigma", 0.2, 0.01, 2.0)
        if model == "sv":
            m = smc.SVModel(mu0, phi, sig)
        else:
            m = smc.RegimeSVModel([mu0 - 0.8, mu0 + 0.8], [phi, phi], [sig, sig], [[0.98, 0.02], [0.05, 0.95]], [0.5, 0.5])
        runs = [smc.particle_filter(x, m, N, method=method, scheme=scheme, ess_threshold=thr, seed=_int(body, "seed", 0, 0, 10 ** 6) + i) for i in range(reps)]
        r0 = runs[0]
        stride = _stride(len(x))
        data = {"probability_kind": "filtered", "model": model, "method": method, "scheme": scheme, "n_particles": N, "n": len(x), "stride": stride, "units": s["units"], "dates": None if s["dates"] is None else _thin(s["dates"], stride),
                "series": _thin(x, stride), "volatility": _thin(np.exp(r0.filtered_mean[:, -1] / 2), stride), "log_volatility_mean": _thin(r0.filtered_mean[:, -1], stride), "ess": _thin(r0.ess, stride),
                "resampled_share": float(r0.resampled.mean()), "loglik": [r.loglik for r in runs], "loglik_mc_se": float(np.std([r.loglik for r in runs], ddof=1) / np.sqrt(reps)) if reps > 1 else None,
                "regime_probabilities": None if r0.regime_probs is None else _thin(r0.regime_probs[:, 1], stride), "min_ess": float(r0.ess.min()),
                "calibration": {"first": 0, "last": k - 1, "realtime_from": k, "note": CAL_NOTE.format(k=k)},
                "model_parameters": {"mu": mu0, "phi": phi, "sigma": sig, "note": "fixed, not estimated: mu is the log of the variance of the calibration window (or your log_variance); run with repeats > 1 to see the Monte Carlo error of the log-likelihood"}}
        return self._envelope("regimes_smc", data, s["source"], ["Filtered particle approximation; no smoother is offered (it would be look-ahead)."], s["label"])

    # ------------------------------------------------------------------------------------------------------------------------------------ breaks
    def breaks(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"tests", "trim", "chow_index", "max_breaks", "min_seg", "cost", "reps", "ref_n", "k", "h", "seed"}, "/api/regimes/bayes/breaks")
        s = self._series(body, LIMITS["breaks"], 40)
        x, dates, T = s["x"], s["dates"], len(s["x"])
        tests = body.get("tests", ["supf", "cusum", "bai_perron", "page"])
        if not isinstance(tests, list) or not tests or any(t not in ("chow", "supf", "cusum", "page", "bai_perron") for t in tests):
            raise ApiError("tests must be a non-empty list of chow, supf, cusum, page, bai_perron")
        trim = _num(body, "trim", 0.15, 0.05, 0.4)
        out: dict = {}
        stride = _stride(T)
        date_at = lambda i: None if dates is None or i is None else dates[int(i)]
        try:
            if "chow" in tests:
                ci = _int(body, "chow_index", T // 2, 3, T - 3)
                out["chow"] = {**rbk.chow_test(x, ci), "date": date_at(ci)}
            if "supf" in tests:
                st = rbk.sup_f_test(x, None, trim)
                reps = _int(body, "reps", 1000, 200, 3000)
                crit = rbk.supf_critical_value(T, 1, trim, 0.05, reps=reps, seed=_int(body, "seed", 0, 0, 10 ** 6))
                asym = rbk.asymptotic_supf_critical_value(1, trim, 0.05, reps=3000, grid=500, seed=1)
                out["supf"] = {"sup_f": st["sup_f"], "sup_wald": st["sup_wald"], "break_index": st["break_index"], "date": date_at(st["break_index"]), "trim": trim, "critical_5pct_finite_sample": crit, "critical_5pct_asymptotic_wald": asym,
                               "reject_5pct": bool(st["sup_f"] > crit), "f_path": _thin(st["f_path"], stride), "path_index": _thin(st["candidates"], stride), "simulation_reps": reps, "kind": "retrospective",
                               "note": "the finite-sample value is simulated for n = %d under iid Gaussian errors; with heteroskedastic or autocorrelated data the size is wrong" % T}
            if "cusum" in tests:
                c = rbk.ols_cusum(x)
                out["cusum"] = {"statistic": c["statistic"], "p_value": c["p_value"], "critical_5pct": c["critical_5pct"], "argmax": c["argmax"], "date": date_at(c["argmax"]), "path": _thin(c["path"], stride), "kind": "retrospective"}
            if "page" in tests:
                ref_n = _int(body, "ref_n", min(60, T // 3), 10, T - 10)
                mu0, sd0 = float(np.mean(x[:ref_n])), float(np.std(x[:ref_n], ddof=1))
                if sd0 <= 0:
                    raise ApiError("the reference window has no variance")
                pc = rbk.page_cusum(x[ref_n:], mu0, sd0, _num(body, "k", 0.5, 0.0, 5.0), _num(body, "h", 5.0, 1.0, 50.0))
                al = None if pc["alarm"] is None else ref_n + pc["alarm"]
                out["page"] = {"reference": {"mean": mu0, "sd": sd0, "n": ref_n}, "alarm_index": al, "alarm_date": date_at(al), "direction": pc["direction"],
                               "estimated_change_index": None if pc["estimated_change_index"] is None else ref_n + pc["estimated_change_index"], "up": _thin(pc["up"], _stride(len(pc["up"]))), "down": _thin(pc["down"], _stride(len(pc["down"]))),
                               "kind": "online", "note": "reference mean and sd come from the first %d observations only; the statistic at t uses data up to t" % ref_n}
            if "bai_perron" in tests:
                mb = _int(body, "max_breaks", 4, 1, 6)
                ms = _int(body, "min_seg", max(10, T // 10), 5, T // 2)
                cost = _choice(body, "cost", "ssr", ("ssr", "gaussian"))
                bp = rbk.bai_perron(x, None, mb, ms, cost)
                sel = bp.selected["bic"]
                out["bai_perron"] = {"breaks_by_number": {str(m): v for m, v in bp.breaks.items()}, "dates_by_number": {str(m): [date_at(i) for i in v] for m, v in bp.breaks.items()}, "criteria": {str(m): c for m, c in bp.criteria.items()},
                                     "selected": bp.selected, "segments": [{**sg, "start_date": date_at(sg["start"]), "end_date": date_at(sg["end"] - 1)} for sg in bp.segments["bic"]], "min_segment": ms, "cost": cost, "kind": "retrospective",
                                     "note": "global least-squares segmentation by dynamic programming; the number of breaks is chosen by BIC / LWZ, not by Bai-Perron's sequential tests (not implemented)"}
        except ValueError as error:
            raise ApiError(str(error)) from None
        data = {"n": T, "units": s["units"], "stride": stride, "dates": None if dates is None else _thin(dates, stride), "series": _thin(x, stride), "results": out,
                "probability_kind": "none", "note": "Chow, sup-F, OLS-CUSUM and Bai-Perron are retrospective (they use the whole sample); only Page's CUSUM is online."}
        return self._envelope("regimes_breaks", data, s["source"], ["Tests assume a constant-mean model with iid errors; they detect changes in the mean only."], s["label"])

    # ------------------------------------------------------------------------------------------------------------------------------------ policy
    def policy(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"budgets", "lo", "hi", "haircut", "threshold", "persistence", "cooldown_days", "days_since_last", "side", "sensitivity", "mean_run", "fit_fraction", "target_vol"}, "/api/regimes/bayes/policy")
        s = self._series(body, LIMITS["policy"], 250)
        x, T = s["x"], len(s["x"])
        frac = _num(body, "fit_fraction", 0.5, 0.3, 0.9)
        k = int(T * frac)
        budgets = body.get("budgets", [1.0, 0.4])
        if not isinstance(budgets, list) or len(budgets) != 2:
            raise ApiError("budgets must be two risk multipliers: calm, stressed")
        try:
            budgets = [_scalar(b, "budgets") for b in budgets]
            fit = rh.fit_sticky_hmm(x[:k], 2, seed=0, n_init=3).fit
            filt = rh.filter_hmm(x, fit)["probs"]
            path = rh.regime_path(filt, "filtered", "estimated_before", ["calm", "stressed"], source="historical" if s["source"] == "platform" else "user_file").as_of(T - 1)
            out = rb.bocpd_online(x, "student_t", rb.ConstantHazard(_num(body, "mean_run", 100, 2, 2000)), burn_in=min(60, T // 5), short_runs=(5,), keep="none")
            mass = out.short_mass[5]
            dsl = body.get("days_since_last")
            retrain = rp.retrain_signal(mass, threshold=_num(body, "threshold", 0.5, 0.05, 0.99), persistence=_int(body, "persistence", 3, 1, 30), cooldown_days=_int(body, "cooldown_days", 21, 0, 365),
                                        days_since_last=None if dsl in (None, "") else _int(body, "days_since_last", 0, 0, 10000))
            risk = rp.risk_scale(path, budgets, lo=_num(body, "lo", 0.25, 0.01, 1), hi=_num(body, "hi", 1.5, 1, 10), uncertainty_haircut=_num(body, "haircut", 0.0, 0, 1))
            urg = rp.execution_urgency(float(mass[-1]), path, urgency_by_regime=[1.0, 0.7], side=_choice(body, "side", "derisk", ("derisk", "add_risk", "neutral")), sensitivity=_num(body, "sensitivity", 1.0, 0, 5))
            covs = np.array([fit.covars[0], fit.covars[1]]).reshape(2, 1, 1) / 10000.0
            p_now = rb.as_probs(path, "the policy")[-1:]
            mix = rp.mixture_covariance(covs, p_now)
            tv = _num(body, "target_vol", 0.10, 0.01, 1.0)
            vt = rp.volatility_target_scale([1.0], covs, path, tv)
        except (ValueError, RuntimeError) as error:
            raise ApiError(str(error)) from None
        uncertainty = rp.regime_uncertainty(path)
        data = {"probability_kind": "filtered", "as_of_index": T - 1, "as_of": None if s["dates"] is None else s["dates"][-1], "regime_probabilities_now": dict(zip(["calm", "stressed"], filt[-1].tolist())),
                "regime_uncertainty_now": {k_: float(v[-1]) for k_, v in uncertainty.items() if k_ in ("normalised_entropy", "max_prob", "margin", "effective_regimes")},
                "changepoint_short_run_mass_now": float(mass[-1]), "retrain": retrain.to_dict(), "risk_scale": risk.to_dict(), "execution_urgency": urg.to_dict(), "mixture_volatility_annualised_unit_weight": float(np.sqrt(252 * mix["cov"][0, 0])),
                "volatility_target": vt, "parameters": "regime model fitted on the first %d%% of the series; the probabilities for the whole series are filtered, and the recommendation uses the last row" % round(100 * frac),
                "claim": "These are rule-based recommendations from filtered evidence with the parameters shown. No improvement in profit is claimed or estimated: that needs out-of-sample evidence."}
        return self._envelope("regimes_policy", data, s["source"], ["Recommendations only; nothing is retrained, resized or traded."], s["label"])

    # ------------------------------------------------------------------------------------------------------------------------------------ simulate / illustration
    def simulate(self, body: dict) -> dict:
        _only(body, {"study", "n_sims", "seed", "T", "mean_run", "threshold", "hsmm"}, "/api/regimes/bayes/simulate")
        study = str(body.get("study") or "")
        if study not in SIM_LIMITS:
            raise ApiError(f"study must be one of {list(SIM_LIMITS)}")
        lo, hi = SIM_LIMITS[study]
        n = _int(body, "n_sims", lo, lo, hi)
        seed = _int(body, "seed", 2026, 0, 2 ** 31 - 1)
        T = _int(body, "T", {"detection": 400, "hazard": 600, "hmm_recovery": 1000, "calibration": 600, "smoothing_bias": 500}[study], 100, 800 if study in ("hazard", "calibration", "detection") else (1500 if study == "hmm_recovery" else 1000))
        try:
            if study == "detection":
                out = rs.detection_study(n, T, _num(body, "mean_run", 100, 20, 400), seed=seed, threshold=_num(body, "threshold", 0.5, 0.2, 0.99))
            elif study == "hazard":
                out = rs.hazard_recovery_study(n, T, _num(body, "mean_run", 60, 20, 300), seed)
            elif study == "hmm_recovery":
                out = rs.hmm_recovery_study(n, T, seed, hsmm=_bool(body, "hsmm", False))
            elif study == "calibration":
                out = rs.calibration_study(n, T, seed)
            else:
                out = rs.smoothing_bias_demo(n, T, seed)
        except (ValueError, RuntimeError) as error:
            raise ApiError(str(error)) from None
        out["seed"] = seed
        return self._envelope("regimes_simulation", out, "simulated", ["Synthetic data with known regimes: this shows how the methods behave under stated assumptions, not how any market behaves."], "synthetic simulation")

    def illustration(self, body: dict) -> dict:
        _only(body, {"ticker", "start", "end", "fit_fraction", "mean_run", "threshold", "short_run"}, "/api/regimes/bayes/illustration")
        try:
            out = rs.historical_illustration(_choice(body, "ticker", "SPY", tuple(rs.available_tickers())), _date(body, "start") or "2006-01-01", _date(body, "end"), _num(body, "fit_fraction", 0.5, 0.3, 0.9), _num(body, "mean_run", 250, 20, 2000),
                                             threshold=_num(body, "threshold", 0.5, 0.2, 0.99), short=_int(body, "short_run", 5, 0, 30))
        except ValueError as error:
            raise ApiError(str(error)) from None
        if out["n"] > LIMITS["illustration"]:
            raise ApiError("the window is too long")
        return self._envelope("regimes_illustration", out, "platform", ["Historical illustration: detectors' output on an offline price file; there is no ground truth, nothing is scored, no performance is claimed."], f"{out['ticker']} offline daily prices")
