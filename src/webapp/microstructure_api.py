"""Market microstructure endpoints: Hawkes processes on **simulated or user-supplied event data** (``src/microstructure/hawkes*.py``).

``GET  /api/microstructure/catalog``      models with their assumptions and references, simulation scenarios, size caps, and the exact event data a real calibration needs
``GET  /api/microstructure/studies``      the larger precomputed synthetic studies (``reports/microstructure_hawkes_studies.json``), if the script was run
``POST /api/microstructure/simulate``     simulate events (Hawkes by thinning or branching, log-Gaussian/shot-noise Cox, order-book stream) with theory
``POST /api/microstructure/fit``          maximum likelihood / elastic-net fit, branching ratio and stability, kernels, fitted intensity path, excitation network
``POST /api/microstructure/diagnostics``  time-rescaling goodness of fit (KS, Q-Q, Ljung-Box per component), optional parametric bootstrap
``POST /api/microstructure/forecast``     out-of-sample intensity / count forecasts, log predictive likelihood against Poisson and Cox, liquidity-shock probabilities
``POST /api/microstructure/spurious``     the common-factor investigation (job)
``POST /api/microstructure/recovery``     parameter recovery study (job)
``POST /api/microstructure/cancellation`` queue-dependent cancellation (job);  ``/network`` cross-asset or order-book excitation networks (job)
``POST /api/microstructure/market_making``, ``/execution``   strategy studies in the synthetic flow world (jobs);  ``/lob`` adapters on the zero-intelligence book (job)

Every payload says where its events came from: ``simulated`` (the default) or ``user_file`` (events posted in the request).  The platform ships no event-level data, so nothing here is calibrated to a
market; the catalogue names the data a real calibration would need.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..assets import common
from ..microstructure import hawkes as hk
from ..microstructure import hawkes_apps as ha
from ..microstructure import hawkes_diag as hd
from ..microstructure import hawkes_sim as hs
from .api import ApiError
from .payload import clean
from .sequential_api import _bool, _only

MAX_EVENTS_SIM = 6000
MAX_EVENTS_FIT = 6000
MAX_EVENTS_POWER = 2500
MAX_USER_EVENTS = 20000
MAX_D = 6
STUDIES_FILE = "reports/microstructure_hawkes_studies.json"

DATA_REQUIRED = {
    "needed": ["timestamped trades (exchange time, millisecond or finer) with the aggressor side, or trade price plus the quotes prevailing just before each trade for Lee-Ready classification",
               "limit-order-book messages (add, cancel, execute) with side and price level, and order sizes, for order-book event networks and queue-dependent cancellation",
               "the venue / feed and the tick size, and the trading-session calendar (auctions and halts excluded or modelled)",
               "at least a few thousand events per component and per regime for stable branching estimates; several sessions to check stationarity",
               "an observable common signal (index futures intensity, scheduled news times, volatility regime) if a common-factor-adjusted model is to be identified"],
    "not_sufficient": "daily or intraday OHLCV bars: counts per bar discard the event times that the Hawkes likelihood uses and cannot identify kernel shape, decay or branching ratio",
    "status": "no event-level data is shipped with the platform; every calibration item is Blocked until such data are supplied (use source = user_file)"}

MODELS = {
    "hawkes_exp": {"label": "Hawkes, exponential kernel", "formula": "lambda_i(t) = mu_i + sum_j sum_{s<t, s in N_j} alpha_ij beta_ij exp(-beta_ij (t - s))",
                   "assumptions": ["stationary if the spectral radius of alpha is below 1", "excitatory (non-negative) kernels", "events strictly before t only; ties do not excite each other", "empty history before time 0"],
                   "references": ["Hawkes (1971)", "Ozaki (1979)", "Bacry, Mastromatteo and Muzy (2015)"]},
    "hawkes_power": {"label": "Hawkes, power-law kernel", "formula": "phi(t) = alpha (eta - 1) c^(eta - 1) (t + c)^(-eta), optionally truncated at H",
                     "assumptions": ["eta and c are shared by all pairs", "eta and c trade off: the kernel mass over a few lags is identified better than either", "O(n m) likelihood (m events per window)"], "references": ["Bacry, Mastromatteo and Muzy (2015)"]},
    "marked": {"label": "Marked Hawkes", "formula": "excitation of an event is multiplied by (m / m_ref)^gamma (mark = trade size)", "assumptions": ["marks are independent of the past given the type", "positive marks"], "references": ["Daley and Vere-Jones (2003)"]},
    "state_dependent": {"label": "State-dependent Hawkes", "formula": "mu and alpha switch with an observable piecewise-constant state z(t)", "assumptions": ["the state is known in real time", "stability of a switching system is only screened"], "references": ["(model implemented from its definition)"]},
    "factor_adjusted": {"label": "Common-factor-adjusted Hawkes (Cox immigration)", "formula": "baseline mu_i exp(kappa_i x(t)) with an observable common factor x(t)",
                        "assumptions": ["the factor is exogenous and observed (or proxied) point-in-time", "a latent factor with no proxy is not identified from second-order information (Jung and Lee 2026)"], "references": ["Jung and Lee (2026), arXiv:2610.19428"]},
    "cox": {"label": "Cox process benchmark", "formula": "Poisson given an exogenous random intensity mu_i exp(kappa_i x(t)): log-Gaussian (OU) or shot-noise factor", "assumptions": ["no excitation", "factor held constant on a grid of width dt"], "references": ["Cox (1955)", "Daley and Vere-Jones (2003)"]},
    "penalised": {"label": "Elastic-net Hawkes", "formula": "minimise -loglik/n + l1 sum alpha_ij + (l2/2) sum alpha_ij^2 with proximal gradient", "assumptions": ["decay rates held fixed", "estimates are shrunk (biased) by design", "stability restored by rescaling: a heuristic"],
                  "references": ["(standard proximal-gradient elastic net; no specific paper claimed)"]}}
REFERENCES = ["Hawkes (1971) Biometrika 58(1):83-90", "Ogata (1981) IEEE Trans. Inf. Theory 27(1):23-31", "Ozaki (1979) Ann. Inst. Statist. Math. 31:145-155", "Bacry, Mastromatteo, Muzy (2015) Market Microstructure and Liquidity 1(1):1550005, arXiv:1502.04592",
              "Bacry and Muzy (2014) Quantitative Finance 14(7):1147-1166", "Bacry, Delattre, Hoffmann, Muzy (2013) Quantitative Finance 13(1):65-77", "Brown, Barbieri, Ventura, Kass, Frank (2002) Neural Computation 14(2):325-346",
              "Jung and Lee (2026) arXiv:2610.19428"]


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(body: dict, key: str, default, lo: float, hi: float) -> float:
    """A strictly typed number in [lo, hi]: JSON numbers only (no strings, booleans or lists)."""
    v = body.get(key, default)
    if not _is_number(v):
        raise ApiError(f"{key} must be a number")
    v = float(v)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ApiError(f"{key} must be between {lo:g} and {hi:g}")
    return v


def _int(body: dict, key: str, default, lo: int, hi: int) -> int:
    """A strictly typed whole number in [lo, hi]: 1.5 and '2' are refused rather than truncated or converted."""
    v = body.get(key, default)
    if not _is_number(v) or (isinstance(v, float) and not v.is_integer()):
        raise ApiError(f"{key} must be a whole number")
    if not lo <= v <= hi:
        raise ApiError(f"{key} must be between {lo} and {hi}")
    return int(v)


def _arr(body, key, default=None, n=None, lo=None, hi=None, positive=False):
    v = body.get(key, default)
    if v is None and key in body:
        raise ApiError(f"{key} must not be null: leave it out to use the default")
    if v is None:
        return None
    if _is_number(v):
        v = [v]
    if not isinstance(v, (list, tuple)) or not all(_is_number(x) or (isinstance(x, (list, tuple)) and all(_is_number(y) for y in x)) for x in v):
        raise ApiError(f"{key} must be a number or a list of numbers")
    try:
        a = np.array(v, float)
    except (TypeError, ValueError):
        raise ApiError(f"{key} must be numeric") from None
    if not np.all(np.isfinite(a)):
        raise ApiError(f"{key} must be finite")
    if n is not None and a.size != n:
        raise ApiError(f"{key} needs {n} value(s)")
    if positive and np.any(a <= 0):
        raise ApiError(f"{key} must be positive")
    if (lo is not None and np.any(a < lo)) or (hi is not None and np.any(a > hi)):
        raise ApiError(f"{key} must lie in [{lo}, {hi}]")
    return a


class MicrostructureApi:
    def __init__(self, app):
        self.app = app

    def get_routes(self) -> dict:
        return {"/api/microstructure/catalog": self.catalog, "/api/microstructure/studies": self.studies}

    def post_routes(self) -> dict:
        p = "/api/microstructure/"
        return {p + "simulate": self.simulate, p + "fit": self.fit, p + "diagnostics": self.diagnostics, p + "forecast": self.forecast, p + "spurious": self.spurious, p + "recovery": self.recovery,
                p + "cancellation": self.cancellation, p + "network": self.network, p + "market_making": self.market_making, p + "execution": self.execution, p + "lob": self.lob}

    # ------------------------------------------------------------------------------------------------------------------------------------ helpers
    def _env(self, kind: str, data: dict, label: str, notes=()) -> dict:
        part = "user_file" if label == "user_file" else "simulated"
        data = dict(data)
        for reserved in ("notes", "warnings", "source", "sources", "kind", "as_of"):                    # keys the provenance envelope owns: the method's own text moves to method_<key>
            if reserved in data:
                data[f"method_{reserved}"] = data.pop(reserved)
        return clean(common.envelope(kind, {**data, "event_source": label}, {"microstructure": part}, [], None,
                                     ["Hawkes models are fitted to event times; the events are " + ("supplied by the user" if label == "user_file" else "SIMULATED (synthetic): nothing here is calibrated to a market"), *notes]))

    def _job(self, label: str, work) -> dict:
        return self.app.submit_task(label, lambda progress: work())

    def _scenario(self, sc: dict) -> tuple:
        """``(EventData, Covariates | None, params_or_None, info)`` for a simulation scenario."""
        if not isinstance(sc, dict):
            raise ApiError("scenario must be an object")
        _only(sc, {"model", "D", "mu", "alpha", "beta", "kernel", "eta", "c", "H", "T", "seed", "method", "gamma", "mark_sigma", "loadings", "sd", "theta", "shock_rate", "decay", "state_period", "state_alpha_scale", "state_mu_scale"}, "scenario")
        model = str(sc.get("model", "hawkes"))
        T = _num(sc, "T", 200.0, 5.0, 5000.0)
        seed = _int(sc, "seed", 1, 0, 2 ** 31 - 1)
        if model == "book":
            T = min(T, 250.0)
            ev, cov, info = hs.simulate_book_events(T, seed)
            return ev, cov, None, {**info, "model": "book"}
        D = _int(sc, "D", 2, 1, 4)
        if model in ("cox", "cox_loggaussian", "cox_shotnoise"):
            mu = _arr(sc, "mu", [1.0] * D, D, 1e-6, 1e4, positive=True)
            if float(mu.sum()) * T > MAX_EVENTS_SIM:                                            # the analytic expected count, BEFORE anything is allocated
                raise ApiError(f"the scenario would produce about {float(mu.sum()) * T:.3g} events; at most {MAX_EVENTS_SIM}: shorten T or lower mu")
            shot = model == "cox_shotnoise"
            kap = _arr(sc, "loadings", [1.0] * D, D, -5.0 if shot else -10.0, 5.0 if shot else 10.0)
            theta = _num(sc, "decay", 2.0, 0.05, 50) if shot else _num(sc, "theta", 1.0, 0.05, 20)
            dt = max(min(0.25 / theta, T / 50.0), T / 20000.0)                                  # at most 20000 grid pieces
            try:
                if shot:
                    rate = _num(sc, "shock_rate", 0.5, 0.01, 10)
                    if rate * T > 5000:
                        raise ApiError("shock_rate x T is at most 5000 shocks")
                    ev, cov, info = hs.simulate_cox_shotnoise(T, mu, kap, rate, theta, 1.0, dt, seed, max_events=MAX_EVENTS_SIM)
                else:
                    ev, cov, info = hs.simulate_cox_loggaussian(T, mu, kap, _num(sc, "sd", 0.7, 0.05, 2.0), theta, dt, seed, max_events=MAX_EVENTS_SIM)
            except (hs.SimulationError, ValueError, FloatingPointError, OverflowError, MemoryError) as e:
                raise ApiError(f"the Cox scenario cannot be simulated: {e}") from None
            if ev.n > MAX_EVENTS_SIM:
                raise ApiError(f"the scenario produced {ev.n} events; at most {MAX_EVENTS_SIM}: shorten T or lower mu")
            return ev, cov, None, {**info, "model": model}
        if model != "hawkes":
            raise ApiError("model must be hawkes, cox_loggaussian, cox_shotnoise or book")
        kernel = str(sc.get("kernel", "exp"))
        if kernel not in ("exp", "power"):
            raise ApiError("kernel must be exp or power")
        mu = _arr(sc, "mu", [0.5] * D, D, 1e-6, 1e4, positive=True)
        al = _arr(sc, "alpha", None, None, 0.0, 50.0)
        al = np.diag(np.full(D, 0.4)) if al is None else al.reshape(D, D) if al.size == D * D else np.full((D, D), float(al.ravel()[0])) if al.size == 1 else None
        if al is None:
            raise ApiError("alpha must be a D x D matrix (or a scalar)")
        kw = {}
        if kernel == "power":
            kw = {"eta": _num(sc, "eta", 2.5, 1.05, 10), "c": _num(sc, "c", 0.5, 1e-4, 100), "H": _num(sc, "H", 1e9, 0.1, 1e9)}
            kw["H"] = math.inf if kw["H"] >= 1e9 else kw["H"]
        mark_sigma = _num(sc, "mark_sigma", 0.5, 0.05, 2.0)
        gamma = _num(sc, "gamma", 0.0, -3.0, 3.0)
        beta = _num(sc, "beta", 6.0, 0.05, 500.0)
        ew = math.exp(gamma * (gamma - 1.0) * mark_sigma ** 2 / 2.0) if gamma != 0.0 else 1.0     # E[(m / m_ref)^gamma] for the unit-mean log-normal marks, m_ref = 1
        ew_vec = np.full(D, ew)
        period = _num(sc, "state_period", 0.0, 0.0, T)
        cov = None
        if period > 0.0:
            if period < T / 2000.0:
                raise ApiError("state_period is at least T / 2000")
            a_s, m_s = _num(sc, "state_alpha_scale", 2.0, 0.0, 10.0), _num(sc, "state_mu_scale", 1.0, 0.1, 10.0)
            edges = np.r_[np.arange(0.0, T, period), T]
            cov = hk.make_covariates(T, edges, np.arange(len(edges) - 1) % 2)
            p = hk.HawkesParams(np.vstack([mu, mu * m_s]), np.stack([al, al * a_s]), beta, kernel=kernel, gamma=np.full(D, gamma), **kw)
        else:
            if "state_alpha_scale" in sc or "state_mu_scale" in sc:
                raise ApiError("state_alpha_scale / state_mu_scale need state_period > 0")
            p = hk.HawkesParams.simple(mu, al, beta, kernel=kernel, gamma=np.full(D, gamma), **kw)
        st = hk.stability_report(p, None, cov, mean_weights=ew_vec)
        worst = max([st["branching_ratio"], *st["per_state_branching_ratio"]])
        if worst >= 0.98:
            raise ApiError(f"branching ratio {worst:.3f} (including the mean mark weight {ew:.3f}) is too close to or above 1: the process is (near-)unstable and cannot be simulated or fitted reliably")
        sampler = hs.lognormal_marks(mark_sigma) if gamma != 0.0 else None
        method = str(sc.get("method", "cluster"))
        sim = {"cluster": hs.simulate_cluster, "thinning": hs.simulate_hawkes}.get(method)
        if sim is None:
            raise ApiError("method must be cluster or thinning")
        occ = cov.occupancy() if cov is not None and cov.Z == p.Z else None
        theory = float((hs.theory_mean_intensity(p, None, ew_vec, occ) * T).sum())
        if theory > MAX_EVENTS_SIM:
            raise ApiError(f"the scenario would produce about {theory:.0f} events; at most {MAX_EVENTS_SIM}: shorten T or lower mu")
        try:
            ev = sim(p, T, seed=seed, cov=cov, mark_sampler=sampler, max_events=MAX_EVENTS_SIM * 2, names=[f"type{i}" for i in range(D)])
        except hs.SimulationError as e:
            raise ApiError(str(e)) from None
        info = {"model": "hawkes", "kernel": kernel, "method": method, "branching_ratio": st["branching_ratio"], "theory_mean_intensity": st.get("stationary_mean_intensity"), "true_phi": st["kernel_integral_matrix"],
                "true_mu": mu.tolist(), "true_alpha": al.tolist(), "mean_mark_weight": ew}
        if cov is not None:
            info.update({"states": 2, "true_per_state_branching_ratio": st["per_state_branching_ratio"], "state_occupancy": st["occupancy"], "true_alpha_state1": (al * a_s).tolist(), "true_mu_state1": (mu * m_s).tolist(),
                         "note": "branching ratio and true_phi are occupancy-weighted; see true_per_state_branching_ratio"})
        return ev, cov, p, info

    def _events(self, body: dict) -> tuple:
        """``(EventData, Covariates | None, params | None, info, label)`` from ``body['source']`` = ``simulated`` (with ``scenario``) or ``user_file`` (with ``events``)."""
        src = str(body.get("source", "simulated"))
        if src == "simulated":
            ev, cov, p, info = self._scenario(body.get("scenario") or {})
            return ev, cov, p, info, "simulated"
        if src != "user_file":
            raise ApiError("source must be simulated or user_file")
        e = body.get("events")
        if not isinstance(e, dict):
            raise ApiError("events must be an object {times, types, T?, marks?, names?}: there is no event-level data on the platform, supply your own")
        _only(e, {"times", "types", "T", "marks", "names", "state"}, "events")
        times, types = e.get("times"), e.get("types")
        if not isinstance(times, list) or not isinstance(types, list) or len(times) != len(types) or not 10 <= len(times) <= MAX_USER_EVENTS:
            raise ApiError(f"times and types must be lists of equal length between 10 and {MAX_USER_EVENTS}")
        if e.get("T") is not None and not _is_number(e["T"]):
            raise ApiError("T must be a number")
        try:
            t = np.array(times, float)
            ty = np.array(types, float)
            if not np.all(np.isfinite(t)) or not np.all(np.isfinite(ty)) or np.any(ty != np.round(ty)) or ty.min() < 0:
                raise ApiError("times must be finite and types non-negative whole numbers")
            T = float(e["T"]) if e.get("T") is not None else float(t.max()) * (1 + 1e-9) + 1e-9
            marks = np.array(e["marks"], float) if e.get("marks") is not None else None
            if marks is not None and marks.shape != t.shape:
                raise ApiError("marks must have one value per event")
            D = int(ty.max()) + 1
            if D > MAX_D or D < 1:
                raise ApiError(f"between 1 and {MAX_D} event types are supported")
            names = e.get("names")
            if names is not None and (not isinstance(names, list) or len(names) != D):
                raise ApiError("names must have one entry per event type")
            ev = hk.EventData.from_stream(t, ty.astype(int), T, D, marks, names, "user_file")
            cov = None
            if e.get("state") is not None:
                stt = e["state"]
                if not isinstance(stt, dict) or set(stt) != {"edges", "values"}:
                    raise ApiError("state must be {edges: [0, ..., T], values: [one non-negative whole number per piece]} (piecewise constant, known in real time)")
                ed, vals = np.array(stt["edges"], float), np.array(stt["values"], float)
                if len(ed) > 5001 or vals.ndim != 1 or len(vals) != len(ed) - 1 or np.any(vals != np.round(vals)) or vals.min() < 0 or vals.max() > 3:
                    raise ApiError("state needs one whole-number label (0 to 3) per piece, at most 5000 pieces")
                cov = hk.make_covariates(T, ed, vals.astype(int))
        except ApiError:
            raise
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            raise ApiError(f"events: {error}") from None
        return ev, cov, None, {"model": "user events", "n_events": ev.n}, "user_file"

    BASE_KEYS = {"source", "scenario", "events", "kernel", "tie", "marked", "use_factor", "use_state", "l1", "l2", "max_branching", "std_errors", "H", "n_starts"}

    def _fit_opts(self, body: dict, ev: hk.EventData, cov, extra=()) -> dict:
        _only(body, self.BASE_KEYS | set(extra), "request")
        kernel = str(body.get("kernel", "exp"))
        if kernel not in ("exp", "power"):
            raise ApiError("kernel must be exp or power")
        tie = str(body.get("tie", "shared"))
        if tie not in ("shared", "source", "pair"):
            raise ApiError("tie must be shared, source or pair")
        cap = MAX_EVENTS_POWER if kernel == "power" else MAX_EVENTS_FIT
        if ev.n > cap:
            raise ApiError(f"{ev.n} events: at most {cap} for a {kernel} fit in a request")
        if kernel == "exp" and tie == "pair" and ev.D > 3:
            raise ApiError("pairwise decay rates are limited to 3 components in a request; use shared or source")
        use_factor = _bool(body, "use_factor", False)
        if use_factor and (cov is None or cov.K == 0):
            raise ApiError("use_factor needs a source with a factor (a Cox or order-book scenario)")
        use_state = _bool(body, "use_state", False)
        if use_state and (cov is None or cov.Z < 2):
            raise ApiError("use_state needs a source with a state path that takes at least two values (an alternating-regime scenario via state_period, or events.state)")
        if use_state and kernel == "power":
            raise ApiError("the power-law kernel is implemented for a single state")
        marked = _bool(body, "marked", False)
        if marked and ev.marks is None:
            raise ApiError("marked fit needs marks (a marked scenario or marks in the events)")
        mb = body.get("max_branching", 0.99)
        if mb is not None and mb != "":
            if not _is_number(mb) or not 0.05 <= float(mb) < 1.0:
                raise ApiError("max_branching must be a number in [0.05, 1) (or null for no constraint)")
            mb = float(mb)
        else:
            mb = None
        o = {"kernel": kernel, "tie": tie, "marked": marked, "factor": use_factor, "state": use_state, "max_branching": mb, "n_starts": _int(body, "n_starts", 2, 1, 3),
             "H": _num(body, "H", 1e9, 0.1, 1e9), "std_errors": _bool(body, "std_errors", ev.D <= 3 and ev.n <= 3000), "l1": _num(body, "l1", 0.0, 0.0, 10.0), "l2": _num(body, "l2", 0.0, 0.0, 10.0)}
        if "path_range" in body:
            o["path_range"] = self._path_range(body, ev)
        return o

    @staticmethod
    def _cov_for(cov, o):
        """The covariates a fit uses: the factor columns and/or the state path, as requested (a state-only fit drops the factor columns, a factor-only fit sets every state to 0)."""
        if cov is None or not (o["factor"] or o["state"]):
            return None
        if o["factor"] and o["state"]:
            return cov
        if o["factor"]:
            return hk.Covariates(cov.edges, np.zeros(cov.P, int), cov.factors)
        return hk.Covariates(cov.edges, cov.state, np.zeros((cov.P, 0)))

    def _do_fit(self, ev, cov, o) -> hk.HawkesFit:
        mb = o["max_branching"]
        c = self._cov_for(cov, o)
        if o["l1"] > 0 or o["l2"] > 0:
            if o["kernel"] != "exp" or c is not None or o["marked"]:
                raise ApiError("the elastic-net fit is for the exponential kernel without a factor, a state or marks")
            try:
                return hk.fit_penalised(ev, o["l1"], o["l2"], max_branching=min(mb or 0.95, 0.99))
            except ValueError as e:
                raise ApiError(str(e)) from None
        try:
            return hk.fit_mle(ev, o["kernel"], cov=c, kernel_tie=o["tie"], marked=o["marked"], H=math.inf if o["H"] >= 1e9 else o["H"], max_branching=mb, n_starts=o["n_starts"], std_errors=o["std_errors"])
        except ValueError as e:
            raise ApiError(str(e)) from None

    @staticmethod
    def _path_range(body: dict, ev: hk.EventData):
        r = body.get("path_range")
        if r is None or r == "":
            return None
        if not isinstance(r, (list, tuple)) or len(r) != 2 or not all(_is_number(x) for x in r):
            raise ApiError("path_range must be [a, b]: two numbers")
        a, b = float(r[0]), float(r[1])
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= ev.T):
            raise ApiError("path_range must be [a, b] inside [0, T]")
        return (a, b)

    @staticmethod
    def _grid(ev: hk.EventData, rng, n: int = 300) -> np.ndarray:
        a, b = (0.0, ev.T) if rng is None else rng
        return np.linspace(a, b, n, endpoint=False) + 0.5 * (b - a) / n

    def _fit_payload(self, ev, cov, truth_p, info, body, fit, o) -> dict:
        p = fit.params
        c = self._cov_for(cov, o)
        grid = self._grid(ev, o.get("path_range"))
        lam = hk.intensity_at(ev, p, grid, c)
        D = ev.D
        kt = np.linspace(0, 8.0 / float(np.min(p.beta)) if p.kernel == "exp" else min(50.0, ev.T / 4), 120)
        kernels = []
        for z in range(p.Z):
            for i in range(D):
                for j in range(D):
                    a = float(p.alpha[z, i, j])
                    if a <= 1e-6:
                        continue
                    phi = a * (p.beta[i, j] * np.exp(-p.beta[i, j] * kt) if p.kernel == "exp" else hk._kernel_pdf(kt, p, i, j))
                    kernels.append({"source": ev.names[j], "target": ev.names[i], "alpha": a, "state": z if p.Z > 1 else None, "values": phi.tolist()})
        occ = c.occupancy() if c is not None and c.Z == p.Z else None
        net = ha.excitation_network(p, ev.names, ev, fit.standard_errors, 0.02, np.array(info["true_phi"]) if info.get("true_phi") is not None else None, occupancy=occ)
        bins = np.linspace(grid[0], grid[-1] + (grid[1] - grid[0]), 61)
        emp = [np.histogram(t, bins)[0] / np.diff(bins) for t in ev.times]
        return {"n_events": ev.n, "counts": dict(zip(ev.names, ev.counts.tolist())), "T": ev.T, "names": ev.names, "kernel": p.kernel, "options": {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in o.items()},
                "params": {"mu": p.mu.tolist(), "alpha": p.alpha.tolist(), "beta": p.beta.tolist() if p.kernel == "exp" else None, "eta": p.eta if p.kernel == "power" else None, "c": p.c if p.kernel == "power" else None,
                           "kappa": p.kappa.tolist(), "gamma": p.gamma.tolist()},
                "standard_errors": fit.standard_errors, "loglik": fit.loglik, "aic": fit.aic, "bic": fit.bic, "converged": fit.converged, "message": fit.message, "fit_notes": fit.notes, "stability": fit.stability,
                "kernels": kernels, "kernel_lags": kt.tolist(), "intensity": {"t": grid.tolist(), "fitted": lam.T.tolist(), "empirical_t": (0.5 * (bins[:-1] + bins[1:])).tolist(), "empirical": [e.tolist() for e in emp]},
                "network": net, "truth": {k: info[k] for k in ("branching_ratio", "true_phi", "true_mu", "true_alpha", "theory_mean_intensity", "mean_mark_weight", "states", "true_per_state_branching_ratio", "state_occupancy", "true_alpha_state1", "true_mu_state1")
                                  if k in info},
                "states": {"Z": p.Z, "occupancy": None if occ is None else occ.tolist(), "mu_by_state": p.mu.tolist(), "alpha_by_state": p.alpha.tolist()} if p.Z > 1 else None, "penalty": fit.penalty}

    # ------------------------------------------------------------------------------------------------------------------------------------ routes
    def catalog(self, q: dict) -> dict:
        _only(q, set(), "/api/microstructure/catalog")
        return clean({"models": MODELS, "references": REFERENCES, "caps": {"events_simulated": MAX_EVENTS_SIM, "events_fit": MAX_EVENTS_FIT, "events_power_law_fit": MAX_EVENTS_POWER, "user_events": MAX_USER_EVENTS, "components": MAX_D},
                      "scenarios": ["hawkes", "cox_loggaussian", "cox_shotnoise", "book"], "event_data": DATA_REQUIRED, "event_data_available": False,
                      "applications": ["order arrival and trade intensity forecasting", "liquidity shock forecasting", "order cancellation (queue-dependent)", "cross-asset excitation networks", "order-book event networks", "market making", "execution timing", "spurious cross-excitation study"],
                      "notes": ["every payload is labelled simulated unless the events were supplied (user_file)", "prediction is not causation: excitation is a statistical association between event times, not a structural effect"]})

    def studies(self, q: dict) -> dict:
        _only(q, set(), "/api/microstructure/studies")
        path = Path(getattr(self.app, "root", Path("."))) / STUDIES_FILE
        if not path.exists():
            path = Path(__file__).resolve().parents[2] / STUDIES_FILE
        if not path.exists():
            return clean({"available": False, "reason": f"{STUDIES_FILE} has not been generated: run python scripts/run_microstructure_studies.py"})
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            raise ApiError(f"the stored studies could not be read ({e})") from None
        return clean({"available": True, "label": "simulated, precomputed", **data})

    def simulate(self, body: dict) -> dict:
        _only(body, {"source", "scenario", "path_range"}, "/api/microstructure/simulate")
        if str(body.get("source", "simulated")) != "simulated":
            raise ApiError("simulate only makes synthetic events")
        sc = body.get("scenario") or {}
        if not isinstance(sc, dict):
            raise ApiError("scenario must be an object")
        T_req = _num(sc, "T", 200.0, 5.0, 5000.0)
        pr = None
        if body.get("path_range") not in (None, ""):
            pr = self._path_range(body, hk.EventData([np.zeros(0)], T_req))                       # validated before the simulation is run
        ev, cov, p, info = self._scenario(sc)
        grid = self._grid(ev, pr)
        out = {"n_events": ev.n, "counts": dict(zip(ev.names, ev.counts.tolist())), "T": ev.T, "info": info, "names": ev.names,
               "event_times": [t[: 400].tolist() for t in ev.times], "event_times_truncated": bool(max(len(t) for t in ev.times) > 400)}
        if p is not None:
            out["intensity"] = {"t": grid.tolist(), "true": hk.intensity_at(ev, p, grid).T.tolist()}
            out["empirical_mean_intensity"] = (ev.counts / ev.T).tolist()
        elif cov is not None and cov.K:
            pc = cov.at(grid)
            out["factor"] = {"t": grid.tolist(), "x": cov.factors[pc, 0].tolist()}
        return self._env("microstructure_simulation", out, "simulated")

    def fit(self, body: dict) -> dict:
        ev, cov, p_true, info, label = self._events(body)
        o = self._fit_opts(body, ev, cov, {"path_range"})
        fit = self._do_fit(ev, cov, o)
        return self._env("microstructure_fit", self._fit_payload(ev, cov, p_true, info, body, fit, o), label,
                         ["excitation is association between event times (prediction, not causation)", "the branching ratio is the spectral radius of the kernel-integral matrix"])

    def diagnostics(self, body: dict) -> dict:
        ev, cov, p_true, info, label = self._events(body)
        o = self._fit_opts(body, ev, cov, {"bootstrap", "n_boot"})
        fit = self._do_fit(ev, cov, o)
        c = self._cov_for(cov, o)
        tr = hd.time_rescaling(ev, fit.params, c)
        out = {"time_rescaling": tr, "branching_ratio": fit.branching_ratio, "n_events": ev.n, "names": ev.names}
        n_boot = _int(body, "n_boot", 8, 1, 8) if _bool(body, "bootstrap", False) else 0
        if n_boot:
            if o["kernel"] != "exp" or c is not None or o["l1"] > 0:
                raise ApiError("the bootstrap p-value is implemented for the plain exponential fit")
            out["bootstrap"] = hd.time_rescaling_bootstrap(ev, fit, None, n_boot, seed=1, tie=o["tie"], max_events=MAX_EVENTS_SIM * 2)
        return self._env("microstructure_diagnostics", out, label)

    def forecast(self, body: dict) -> dict:
        ev, cov, _, info, label = self._events(body)
        o = self._fit_opts(body, ev, cov, {"horizon", "split", "quantile", "n_sims", "max_origins"})
        if o["kernel"] != "exp" or o["l1"] > 0 or o["l2"] > 0 or o["marked"]:
            raise ApiError("forecasts use the exponential, unmarked, unpenalised model")
        split = _num(body, "split", 0.7, 0.4, 0.9)
        horizon = _num(body, "horizon", max(ev.T / 100.0, 1e-6), 1e-6, ev.T / 4.0)
        t_split = split * ev.T
        use_cov = self._cov_for(cov, o)
        n_sims, max_origins, quantile = _int(body, "n_sims", 60, 20, 100), _int(body, "max_origins", 15, 5, 25), _num(body, "quantile", 0.9, 0.5, 0.99)
        try:
            models = ha.fit_benchmarks(ev, t_split, cov=use_cov, tie=o["tie"], n_starts=o["n_starts"])
            scores = ha.predictive_scores(ev, models, t_split)
            p = models["hawkes_adjusted" if "hawkes_adjusted" in models else "hawkes_state" if "hawkes_state" in models else "hawkes"][0]
            fc = ha.forecast_intensity(ev, p, t_split, horizon, 60, use_cov.truncate(t_split) if use_cov is not None else None)
            cnt = ha.forecast_evaluation(ev, p, t_split, horizon, None, use_cov, max_origins=150)
            shock = ha.liquidity_shock_evaluation(ev, p, t_split, horizon, _num(body, "quantile", 0.9, 0.5, 0.99), None, _int(body, "n_sims", 60, 20, 100), _int(body, "max_origins", 15, 5, 25), 1, use_cov)
        except ValueError as e:
            raise ApiError(str(e)) from None
        hist_t = np.linspace(max(0.0, t_split - 20 * horizon), t_split + min(20 * horizon, ev.T - t_split), 200, endpoint=False) + 1e-9
        out = {"t_split": t_split, "horizon": horizon, "predictive_scores": scores, "forecast": fc, "count_forecast": cnt, "liquidity_shock": shock, "models_compared": list(models), "names": ev.names,
               "context": {"t": hist_t.tolist(), "intensity": hk.intensity_at(ev.truncate(t_split), p, hist_t[hist_t <= t_split], use_cov).T.tolist() if True else None}, "n_events": ev.n}
        return self._env("microstructure_forecast", out, label, ["models are fitted on events before the split only; every score uses the past of each window only", "the Cox benchmark and the adjusted model need the factor to be observable in real time"])

    # ------------------------------------------------------------------------------------------------------------------------------------ jobs
    def spurious(self, body: dict) -> dict:
        _only(body, {"D", "T", "n_rep", "seed", "true_cross", "sd", "theta", "tie"}, "/api/microstructure/spurious")
        D, T, n_rep = _int(body, "D", 2, 2, 3), _num(body, "T", 450.0, 100.0, 700.0), _int(body, "n_rep", 3, 1, 5)
        kw = {"D": D, "T": T, "n_rep": n_rep, "seed": _int(body, "seed", 1, 0, 2 ** 31 - 1), "true_cross": _num(body, "true_cross", 0.0, 0.0, 0.6), "sd": _num(body, "sd", 0.8, 0.1, 1.5), "theta": _num(body, "theta", 0.7, 0.1, 5.0),
              "n_starts": 2, "tie": str(body.get("tie", "shared"))}
        if kw["tie"] not in ("shared", "source", "pair"):
            raise ApiError("tie must be shared, source or pair")
        return self._job("microstructure: spurious cross-excitation", lambda: self._env("microstructure_spurious", hd.spurious_excitation_study(**kw), "simulated"))

    def recovery(self, body: dict) -> dict:
        _only(body, {"mu", "alpha", "beta", "horizons", "n_rep", "seed"}, "/api/microstructure/recovery")
        hz = body.get("horizons", [100, 400])
        if not isinstance(hz, list) or not 1 <= len(hz) <= 3 or any(not isinstance(x, (int, float)) or not 20 <= x <= 1500 for x in hz):
            raise ApiError("horizons: one to three values between 20 and 1500")
        p = hk.HawkesParams.simple([_num(body, "mu", 0.5, 0.05, 3)], [[_num(body, "alpha", 0.4, 0.0, 0.9)]], _num(body, "beta", 5.0, 0.2, 100))
        n_rep, seed = _int(body, "n_rep", 8, 3, 12), _int(body, "seed", 1, 0, 2 ** 31 - 1)
        return self._job("microstructure: parameter recovery", lambda: self._env("microstructure_recovery", hd.parameter_recovery(p, hz, n_rep, seed), "simulated"))

    def cancellation(self, body: dict) -> dict:
        _only(body, {"T", "seed", "theta_cancel"}, "/api/microstructure/cancellation")
        T, seed, th = _num(body, "T", 200.0, 50.0, 250.0), _int(body, "seed", 2, 0, 2 ** 31 - 1), _num(body, "theta_cancel", 0.1, 0.02, 0.5)
        return self._job("microstructure: queue-dependent cancellation", lambda: self._env("microstructure_cancellation", ha.cancellation_study(T=T, seed=seed, theta_cancel=th, std_errors=False), "simulated"))

    def network(self, body: dict) -> dict:
        _only(body, {"kind", "T", "seed", "n_assets", "common_factor_sd"}, "/api/microstructure/network")
        kind = str(body.get("kind", "cross_asset"))
        T, seed = _num(body, "T", 300.0, 50.0, 400.0), _int(body, "seed", 1, 0, 2 ** 31 - 1)
        if kind == "cross_asset":
            n, sd = _int(body, "n_assets", 3, 2, 4), _num(body, "common_factor_sd", 0.7, 0.0, 1.5)
            edges = ((0, 1, 0.3), (1, 2, 0.25)) if n >= 3 else ((0, 1, 0.3),)
            return self._job("microstructure: cross-asset excitation", lambda: self._env("microstructure_network", ha.cross_asset_study(n, T, seed, sd, edges=edges), "simulated"))
        if kind == "order_book":
            return self._job("microstructure: order-book event network", lambda: self._env("microstructure_network", ha.order_book_network_study(min(T, 250.0), seed), "simulated"))
        raise ApiError("kind must be cross_asset or order_book")

    def market_making(self, body: dict) -> dict:
        _only(body, {"n_paths", "T", "seed", "iota", "gamma", "k", "self_exc"}, "/api/microstructure/market_making")
        w = ha.FlowWorld(self_exc=_num(body, "self_exc", 0.5, 0.0, 0.8), iota=_num(body, "iota", 0.1, 0.0, 0.5))
        kw = {"n_paths": _int(body, "n_paths", 60, 20, 120), "T": _num(body, "T", 30.0, 10.0, 60.0), "seed": _int(body, "seed", 1, 0, 2 ** 31 - 1), "gamma": _num(body, "gamma", 0.1, 0.01, 2.0), "k": _num(body, "k", 1.5, 0.2, 10.0), "world": w}
        return self._job("microstructure: intensity-aware market making", lambda: self._env("microstructure_market_making", {k: v for k, v in ha.market_making_study(**kw).items() if k != "wealth_samples"}, "simulated"))

    def execution(self, body: dict) -> dict:
        _only(body, {"n_paths", "seed", "iota", "depletion", "n_slices", "sensitivity"}, "/api/microstructure/execution")
        w = ha.FlowWorld(iota=_num(body, "iota", 0.15, 0.0, 0.5), sigma=0.4)
        kw = {"n_paths": _int(body, "n_paths", 150, 50, 400), "seed": _int(body, "seed", 1, 0, 2 ** 31 - 1), "depletion": _num(body, "depletion", 1.0, 0.0, 5.0), "n_slices": _int(body, "n_slices", 20, 5, 40),
              "sensitivity": _num(body, "sensitivity", 1.0, 0.0, 3.0), "world": w}
        return self._job("microstructure: execution timing", lambda: self._env("microstructure_execution", ha.execution_timing_study(**kw), "simulated"))

    def lob(self, body: dict) -> dict:
        _only(body, {"n_events", "seed", "bin_width"}, "/api/microstructure/lob")
        n, seed, bw = _int(body, "n_events", 2500, 500, 4000), _int(body, "seed", 1, 0, 2 ** 31 - 1), _num(body, "bin_width", 2.0, 0.2, 50.0)

        def work():
            from ..microstructure.lob import simulate_lob

            lob = simulate_lob(n_events=n, seed=seed)
            ev = ha.lob_frame_to_events(lob)
            f = hk.fit_mle(ev, kernel_tie="shared", n_starts=1, max_branching=0.99)
            tab = ha.intensity_order_flow_table(lob, ev, f.params, bw)
            return self._env("microstructure_lob", {"names": ev.names, "counts": dict(zip(ev.names, ev.counts.tolist())), "phi": hk.branching_matrix(f.params).tolist(), "branching_ratio": f.branching_ratio,
                                                      "flow_table": tab, "note": "the zero-intelligence book has constant-rate limit and market orders and book-size-driven cancellations: its fitted excitation reflects state dependence, not behaviour"}, "simulated")

        return self._job("microstructure: limit-order-book adapters", work)
