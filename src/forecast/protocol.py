"""P29.1.01: the common time-series forecasting protocol, layered on ``forecast.base.Forecaster`` (no second hierarchy).

Every model of Section 29 is a ``Forecaster``. This module adds three things:

``ProtocolSpec``     a frozen, documented card: the input history, the unit of the output (cumulative log return from the origin), the output kind (``samples`` | ``quantiles`` | ``mean_variance``), the
                     minimum history, the information set, the seed policy and the assumptions. ``spec_of`` derives one for every registered forecaster.
``forecast_at``      the single entry point that enforces point-in-time use: the data may be longer than the origin, but only observations dated ``<= as_of`` reach ``fit`` / ``predict``; the fit cut-off is
                     checked to be ``<= as_of`` (``LookaheadError`` otherwise) with the Section 5 timestamp helpers (``utils.timeparse``). Randomness comes from an explicit seed.
adapters             ``VARForecaster``, ``BVARForecaster``, ``VECMForecaster``, ``DFMForecaster`` (multivariate models, previously disconnected from the forecast registry) and ``NetForecaster``
                     (any fit/predict-mean net, e.g. an ``ml.deep`` sequence net, with a residual bootstrap for the spread). Each carries an exogenous ``panel`` that is dated and masked at ``as_of``.

Evidence class: mechanism code; nothing here is an empirical claim. The adapters simulate Gaussian (VAR family) or residual-bootstrap (net) shocks from the fitted model; their spread is only as good as that assumption.
"""

from __future__ import annotations

from ..utils.timeparse import as_timestamp

from src.utils.numeric import checked_counts

from dataclasses import dataclass, asdict

import math

import numpy as np
import pandas as pd

from ..utils.timeparse import TimeInputError, parse_time
from .base import Forecast, ForecastError, Forecaster, History

OUTPUT_KINDS = ("samples", "quantiles", "mean_variance")


class LookaheadError(ForecastError):
    """The fit or the forecast would use an observation dated after the forecast origin."""


@dataclass(frozen=True)
class ProtocolSpec:
    model_id: str
    input_history: str = "History (adjusted close, daily) ending at the origin"
    output_unit: str = "cumulative log return from the origin, (paths, steps)"
    output_kind: str = "samples"
    min_history: int = 500
    horizons: str = "any integer horizon 1..63 trading days"
    information_set: str = "own price history dated <= as_of"
    causal: bool = True
    seeded: bool = True
    assumptions: str = ""
    evidence_class: str = "mechanism (no empirical claim)"

    def __post_init__(self):
        if self.output_kind not in OUTPUT_KINDS:
            raise ValueError(f"output_kind must be one of {OUTPUT_KINDS}")

    def as_dict(self) -> dict:
        return asdict(self)


def spec_of(f: Forecaster) -> ProtocolSpec:
    """The protocol card of a forecaster (its own ``spec`` if an adapter, else derived from its class attributes)."""
    own = getattr(f, "spec", None)
    if isinstance(own, ProtocolSpec):
        return own
    return ProtocolSpec(f.name, min_history=int(f.min_history), assumptions=f.assumes, information_set="own price history" + (" (high/low where present)" if f.needs_range else "") + " dated <= as_of")


def _utc_naive(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The index as naive UTC timestamps: the one convention every origin comparison uses (a tz-aware index is converted, a naive one is taken as UTC, the platform's documented timestamp policy)."""
    return index.tz_convert("UTC").tz_localize(None) if index.tz is not None else index


def check_index(data: History) -> None:
    """A dated history must be non-decreasing: a descending or shuffled index makes 'the rows up to the origin' mean something other than 'the bars dated up to the origin', so it is refused (never silently
    sorted). Tied dates are allowed here (both rows of the same date are visible together and nothing later is: the masking is by date, so ties cannot leak); the econometric fitters are stricter."""
    if data.index is None:
        return
    ix = data.index
    if len(ix) and (ix.isna().any() or not ix.is_monotonic_increasing):
        raise LookaheadError("the history index must be non-decreasing (an unsorted index would expose bars dated after the origin)")


def _position(data: History, origin) -> tuple[int, object]:
    """Position (inclusive) of the last observation visible at ``origin`` and the as_of key (naive-UTC timestamp for dated data, integer otherwise)."""
    check_index(data)
    if isinstance(origin, (int, np.integer)) and not isinstance(origin, bool):
        pos = int(origin)
        if not 0 <= pos < data.n:
            raise LookaheadError("origin outside the data")
        return pos, (as_timestamp(_utc_naive(data.index)[pos], name="origin") if data.index is not None else pos)
    if data.index is None:
        raise LookaheadError("a timestamp origin needs dated data")
    try:
        t = parse_time(origin, "as_of")
    except TimeInputError as exc:
        raise LookaheadError(str(exc)) from None
    pos = int(_utc_naive(data.index).searchsorted(t, side="right")) - 1
    if pos < 0:
        raise LookaheadError("no observation on or before as_of")
    return pos, t


@checked_counts(non_negative=('horizons',), whole=('horizons',))
def summarise(fc: Forecast, kind: str, horizons: tuple[int, ...], levels=None) -> dict:
    """The forecast in one of the declared output kinds, per horizon: ``samples`` (the draws), ``quantiles`` (``{level: value}`` at ``levels``, default ``scoring.LEVELS``) or ``mean_variance`` (mean and unbiased
    variance of the cumulative log return). Units: cumulative log return from the origin (the variance is of that return, not annualised)."""
    from . import scoring as S                                                     # noqa: PLC0415  (module-level import cycles within the package are avoided)

    if kind not in OUTPUT_KINDS:
        raise ValueError(f"output kind must be one of {OUTPUT_KINDS}")
    lv = tuple(S.LEVELS if levels is None else levels)
    if kind == "quantiles" and not all(0.0 < q < 1.0 for q in lv):
        raise ValueError("quantile levels must lie strictly in (0, 1)")
    out = {}
    for h in horizons:
        x = fc.at(int(h))
        if kind == "samples":
            out[int(h)] = x.copy()
        elif kind == "quantiles":
            out[int(h)] = {float(q): float(v) for q, v in zip(lv, np.quantile(x, lv))}
        else:
            out[int(h)] = {"mean": float(x.mean()), "variance": float(np.var(x, ddof=1))}
    return {"kind": kind, "unit": "cumulative log return from the origin", "horizons": out}


@checked_counts(positive=('n',), whole=('n',), maximum={'n': 10_000_000})
def samples_from_quantiles(levels, values, n: int = 500, seed: int = 0) -> np.ndarray:
    """Draws consistent with a quantile forecast (piecewise-linear inverse CDF through the given levels/values, flat tails beyond the outer levels are NOT invented: the outer slopes are extrapolated linearly and
    this is stated). Levels must be strictly increasing in (0, 1) and values non-decreasing (no quantile crossing: refused)."""
    q, v = np.asarray(levels, dtype=float), np.asarray(values, dtype=float)
    if q.ndim != 1 or len(q) < 3 or np.any(np.diff(q) <= 0) or q[0] <= 0 or q[-1] >= 1:
        raise ValueError("need at least three strictly increasing levels in (0, 1)")
    if v.shape != q.shape or not np.all(np.isfinite(v)) or np.any(np.diff(v) < 0):
        raise ValueError("quantile values must be finite and non-decreasing (no crossing)")
    u = (np.arange(int(n)) + 0.5) / int(n)
    if int(n) < 2:
        raise ValueError("n must be at least 2")
    out = np.interp(u, q, v)
    lo, hi = u < q[0], u > q[-1]
    sl = (v[1] - v[0]) / (q[1] - q[0])
    sh = (v[-1] - v[-2]) / (q[-1] - q[-2])
    out[lo] = v[0] + sl * (u[lo] - q[0])
    out[hi] = v[-1] + sh * (u[hi] - q[-1])
    np.random.default_rng(int(seed)).shuffle(out)
    return out


@checked_counts(positive=('n',), whole=('n',), maximum={'n': 10_000_000})
def samples_from_mean_variance(mean: float, variance: float, n: int = 500, seed: int = 0) -> np.ndarray:
    """Gaussian draws for a (mean, variance) forecast: the Gaussian assumption is the adapter's, not the model's, and is stated wherever the draws are scored (the CRPS then equals the Gaussian CRPS up to Monte Carlo error)."""
    if not (math.isfinite(mean) and math.isfinite(variance) and variance > 0):
        raise ValueError("mean must be finite and variance positive")
    z = np.random.default_rng(int(seed)).standard_normal(int(n))
    return float(mean) + math.sqrt(variance) * (z - z.mean()) / z.std(ddof=1)


def forecast_at(model: Forecaster, data: History, origin, horizons: tuple[int, ...], n: int = 500, seed: int = 0) -> Forecast:
    """Point-in-time forecast: mask ``data`` at ``origin`` (an integer position or a timestamp), fit on the masked window, predict, and stamp the information set in ``info``."""
    pos, as_of = _position(data, origin)
    past = data.upto(pos)
    spec = spec_of(model)
    if past.n < spec.min_history:
        raise ForecastError(f"{model.name} needs {spec.min_history} days, {past.n} visible at the origin")
    if past.n - 1 > pos:
        raise LookaheadError("fit cut-off after as_of")
    if past.index is not None:
        cutoff = as_timestamp(_utc_naive(past.index)[-1], name="cutoff")
        if cutoff > as_timestamp(as_of, name="as_of") or (_utc_naive(past.index) > as_timestamp(as_of, name="as_of")).any():          # the check runs on BOTH the integer and the timestamp path
            raise LookaheadError("fit cut-off after as_of")
    else:
        cutoff = pos
    hs = tuple(int(h) for h in horizons)
    rng = np.random.default_rng(int(seed))
    state = model.fit(past.tail(model.window), hs)
    fc = model.predict(state, past.tail(model.lookback), hs, int(n), rng)
    fc.info = {**fc.info, "protocol": {"model": spec.model_id, "as_of": str(as_of), "fit_cutoff": str(cutoff), "observations_used": past.n, "seed": int(seed), "output_kind": spec.output_kind}}
    return fc


# ----------------------------------------------------------------------------------------------------------------------------- panel adapters
class PanelForecaster(Forecaster):
    """A forecaster whose model uses other dated series (``panel``: DataFrame indexed by date). Rows dated after the last day of the history are dropped before use: the panel can never leak the future."""

    family = "Time series"
    mean_signal = True
    min_history = 400
    window = 1000
    lookback = 1000
    kind = "returns"                                        # the panel holds log returns ("returns") or log price levels ("levels")

    def __init__(self, panel: pd.DataFrame, **options):
        if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.DatetimeIndex) or panel.shape[1] < 1:
            raise ForecastError("the panel is a DataFrame of series indexed by date")
        self.panel = panel
        self.options = options

    @property
    def spec(self) -> ProtocolSpec:
        return ProtocolSpec(self.name, min_history=self.min_history, information_set="own price history plus panel columns " + ", ".join(map(str, self.panel.columns)) + " dated <= as_of",
                            assumptions=self.assumes)

    def _frame(self, h: History) -> pd.DataFrame:
        """Target (as return or log level) joined with the panel, restricted to dates <= the history's last date."""
        if h.index is None:
            raise ForecastError("a panel model needs dated history")
        check_index(h)
        hix = _utc_naive(h.index)
        if not hix.is_unique:
            raise ForecastError("a panel model needs a target history with unique dates: duplicated dates make the join with the panel ambiguous (deduplicate explicitly)")
        last = hix[-1]
        pix = _utc_naive(self.panel.index)
        if not pix.is_unique:
            raise ForecastError("the panel has duplicated dates: deduplicate it explicitly")                                          # one convention (naive UTC) for the target and the panel, whatever tz either carries
        pan = self.panel.set_axis(pix).loc[pix <= last]
        if self.kind == "returns":
            tgt = pd.Series(h.r, index=hix[1:], name="target")
        else:
            tgt = pd.Series(np.log(h.close), index=hix, name="target")
        df = pd.concat([tgt, pan], axis=1, join="inner").dropna()
        if len(df) < 0.8 * len(tgt):
            raise ForecastError("the panel covers too little of the history")
        return df

    def fit(self, h: History, horizons):
        return {"df": self._frame(h)}


def _gauss_paths(step_fn, sigma_u, hist, steps, n, rng, k):
    """Simulate ``n`` paths of a VAR-type recursion ``y_t = step_fn(history_list) + u_t``, ``u ~ N(0, sigma_u)``; returns ``(n, steps, k)``."""
    L = np.linalg.cholesky(sigma_u + 1e-14 * np.eye(k))
    out = np.empty((n, steps, k))
    for j in range(n):
        hl = [np.array(x) for x in hist]
        for s in range(steps):
            y = step_fn(hl) + L @ rng.standard_normal(k)
            hl.append(y)
            out[j, s] = y
    return out


class VARForecaster(PanelForecaster):
    name = "var"
    short = "VAR"
    label = "Vector autoregression on returns (target + panel)"
    text = "The target's return and the panel's returns are modelled jointly as a VAR(p); the forecast iterates the fitted recursion with Gaussian shocks of the estimated covariance."
    assumes = "A stable linear VAR with constant, Gaussian, homoskedastic shocks."
    fails = "Daily returns carry almost no linear cross-predictability; the spread ignores volatility clustering."
    heavy = False

    def _fit_var(self, df):
        from ..econometrics.var import fit_var
        return fit_var(df, int(self.options.get("p", 1)))

    def fit(self, h, horizons):
        df = self._frame(h)
        res = self._fit_var(df)
        if not res.is_stable():
            raise ForecastError("the fitted VAR is not stable")
        return {"res": res}

    @checked_counts(positive=('horizons','n'), whole=('horizons','n'))
    def predict(self, state, h, horizons, n, rng):
        df = self._frame(h)
        res = state["res"]
        steps, p, k = max(horizons), res.p, res.k
        Y = df[res.names].to_numpy(float)
        hist = list(Y[-p:])

        def step(hl):
            return res.intercept + sum(res.coefs[j] @ hl[-1 - j] for j in range(p))
        paths = _gauss_paths(step, res.sigma_u, hist, steps, int(n), rng, k)
        return Forecast(np.cumsum(paths[:, :, 0], axis=1), {"p": p, "k": k, "stable": True, "columns": res.names})


class BVARForecaster(VARForecaster):
    name = "bvar"
    short = "BVAR"
    label = "Minnesota Bayesian VAR on returns (target + panel)"
    text = "The VAR with a Minnesota prior in dummy-observation form (Banbura, Giannone, Reichlin 2010): coefficients shrink toward white noise on returns, which stabilises large panels."
    assumes = "The Minnesota prior (own-lag dominance, decaying lag weights) is a sensible shrinkage target."
    fails = "Prior tightness is chosen, not estimated here; a poor choice shrinks real dynamics away."

    def _fit_var(self, df):
        from ..econometrics.factor import fit_bvar
        o = self.options
        return fit_bvar(df, p=int(o.get("p", 1)), lam=float(o.get("lam", 0.2)), random_walk_mean=0.0)


class VECMForecaster(PanelForecaster):
    name = "vecm"
    short = "VECM"
    label = "Vector error-correction model on log price levels (target + panel)"
    text = "Johansen VECM on log price levels with a constant inside the cointegrating relation; forecasts iterate the error-correction recursion with Gaussian shocks."
    assumes = "The levels are I(1) and the chosen rank of cointegrating relations is right."
    fails = "Cointegration among prices is rarely stable out of sample; a wrong rank gives explosive or spuriously mean-reverting forecasts."
    kind = "levels"

    def fit(self, h, horizons):
        from ..econometrics.var import fit_vecm
        df = self._frame(h)
        res = fit_vecm(df, rank=int(self.options.get("rank", 1)), k_ar_diff=int(self.options.get("k_ar_diff", 1)), deterministic="ci")
        return {"res": res, "names": list(df.columns)}

    @checked_counts(positive=('horizons','n'), whole=('horizons','n'))
    def predict(self, state, h, horizons, n, rng):
        df = self._frame(h)
        res = state["res"]
        k = len(res.names)
        d = int(res.k_ar_diff)
        Y = df[state["names"]].to_numpy(float)
        B = res.beta.to_numpy()
        A = res.alpha.to_numpy()

        def step(hl):                                               # hl holds levels; returns the next LEVEL's mean
            ylag = hl[-1]
            ect = ylag @ B[:k] + (B[k:].ravel() if res.det == "ci" else 0.0)
            dy = A @ np.atleast_1d(ect)
            for i in range(d):
                dy = dy + res.gamma[i] @ (hl[-1 - i] - hl[-2 - i])
            return ylag + dy
        steps = max(horizons)
        paths = _levels_paths(step, res.sigma_u, list(Y[-(d + 1):]), steps, int(n), rng, k)
        return Forecast(paths[:, :, 0] - Y[-1, 0], {"rank": res.rank, "k_ar_diff": d, "columns": state["names"]})


def _levels_paths(step, sigma, hist, steps, n, rng, k):
    L = np.linalg.cholesky(sigma + 1e-14 * np.eye(k))
    out = np.empty((n, steps, k))
    for j in range(n):
        hl = [np.array(x) for x in hist]
        for s in range(steps):
            y = step(hl) + L @ rng.standard_normal(k)
            hl.append(y)
            out[j, s] = y
    return out


class DFMForecaster(PanelForecaster):
    name = "dfm"
    short = "Dynamic factor"
    label = "Two-step dynamic factor model on the panel returns (PCA + Kalman)"
    text = "Factors are extracted from the standardised panel (target included); the target's return is its loading times the factors iterated by a factor VAR, plus idiosyncratic noise."
    assumes = "A few common factors drive the panel; factor dynamics are a stable VAR."
    fails = "Daily return panels have weak factor predictability; the factor count is an input (Bai-Ng criteria are available in econometrics.factor)."

    def fit(self, h, horizons):
        from ..econometrics.factor import fit_dynamic_factor
        df = self._frame(h)
        res = fit_dynamic_factor(df, n_factors=int(self.options.get("n_factors", 1)), factor_order=int(self.options.get("factor_order", 1)))
        return {"res": res}

    def predict(self, state, h, horizons, n, rng):
        res = state["res"]
        steps = max(horizons)
        f = res.forecast_factors(steps).to_numpy()
        lam = res.loadings.loc["target"].to_numpy()
        mu, sd = float(res.mean["target"]), float(res.std["target"])
        mean = (f @ lam) * sd + mu
        sig = sd * np.sqrt(float(res.idio_var["target"]) + lam @ res.factor_cov @ lam)
        eps = sig * rng.standard_normal((int(n), steps))
        return Forecast(np.cumsum(mean[None, :] + eps, axis=1), {"n_factors": res.n_factors, "factor_order": res.factor_order})


class NetForecaster(Forecaster):
    """Adapter for any sequence net exposing ``fit(X, y)`` / ``predict(X)`` of the next return from the last ``lags`` returns (e.g. a wrapped ``ml.deep`` net). The one-step mean is iterated; the spread is a
    bootstrap of the training residuals. Causal by construction: fit sees only the visible history."""

    name = "net"
    short = "Net adapter"
    label = "Sequence net on lagged returns (mean) with residual bootstrap"
    family = "Time series"
    text = "A supplied regressor maps the last returns to the next return; paths iterate it and add resampled training residuals."
    assumes = "The net's one-step mean is the conditional mean; residuals are exchangeable."
    fails = "Neural nets on daily returns overfit noise; without a formal benchmark ladder the result is UNVALIDATED."
    min_history = 400
    window = 1000

    @checked_counts(positive=('lags',), whole=('lags',))
    def __init__(self, factory=None, lags: int = 5):
        self.factory = factory
        self.lags = int(lags)

    @property
    def spec(self) -> ProtocolSpec:
        return ProtocolSpec(self.name, min_history=self.min_history, output_kind="samples", assumptions=self.assumes,
                            evidence_class="mechanism (exploratory unless a benchmark verdict exists)")

    def _xy(self, r):
        L = self.lags
        X = np.column_stack([r[L - j - 1: len(r) - j - 1] for j in range(L)])
        return X, r[L:]

    def fit(self, h, horizons):
        if self.factory is None:
            raise ForecastError("a net factory is required")
        r = h.r
        X, y = self._xy(r)
        model = self.factory()
        model.fit(X, y)
        res = y - np.asarray(model.predict(X), float).ravel()
        return {"model": model, "resid": res - res.mean()}

    @checked_counts(positive=('horizons','n'), whole=('horizons','n'))
    def predict(self, state, h, horizons, n, rng):
        steps = max(horizons)
        r = h.r
        last = np.tile(r[-self.lags:][::-1], (int(n), 1))
        out = np.empty((int(n), steps))
        for s in range(steps):
            mu = np.asarray(state["model"].predict(last), float).ravel()
            y = mu + rng.choice(state["resid"], int(n))
            out[:, s] = y
            last = np.column_stack([y, last[:, :-1]])
        return Forecast(np.cumsum(out, axis=1), {"lags": self.lags})


ADAPTERS = {"var": VARForecaster, "bvar": BVARForecaster, "vecm": VECMForecaster, "dfm": DFMForecaster}
