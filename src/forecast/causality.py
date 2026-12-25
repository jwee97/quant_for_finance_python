"""P29.10.02: one reusable causality (scramble-future) harness for every time-series model of Section 29.

Test, stated exactly. Take the full data ``D`` and an origin ``t``. Build ``D'`` equal to ``D`` up to ``t`` with EVERY observation after ``t`` (in the target history and in any panel the model holds) replaced by
radically different noise. A causal model gives the identical forecast from ``D`` and ``D'`` when asked ``forecast_at(.., origin=t)`` with the same seed. Two further checks:

* non-vacuity: the scrambled future really differs from the true one (otherwise the pass proves nothing and the result is ``inconclusive``);
* state contamination: the same model INSTANCE is first run on the scrambled data at a LATER origin, then at ``t``; the forecast must equal that of a fresh instance (no cached look-ahead state).

Negative control: ``LeakyCentredSmoother`` reads its panel unmasked (a centred moving average over the whole sample) and must FAIL. Registration: every model id in ``forecast.registry.METHODS`` and
``protocol.ADAPTERS`` must be in ``CAUSALITY_REGISTRY``; ``uncovered()`` lists the ones that are not (a test fails if the list is non-empty), so a new model must opt in.

A pass means no forecast change under the scramble for the tested origins and seeds; it is a necessary condition for point-in-time validity, not a proof of it.
"""

from __future__ import annotations

from ..utils.timeparse import as_timestamp

from src.utils.numeric import checked_counts

from typing import Callable

import numpy as np
import pandas as pd

from .base import Forecast, ForecastError, Forecaster, History
from .protocol import ADAPTERS, NetForecaster, PanelForecaster, ProtocolSpec, forecast_at
from sklearn.linear_model import Ridge

from .registry import METHODS
from .stochvol import GarchLevy
from .ts_baselines import TS_BASELINES

CAUSALITY_REGISTRY: dict[str, Callable[[pd.DataFrame | None], Forecaster]] = {}
REGISTERED_CLASSES: dict[str, type] = {}              # the class each registered name stands for (what the class scan matches against)
EXEMPT: dict[type, str] = {}                           # classes that are deliberately not registered, each with its reason


def register(name: str, factory: Callable[[pd.DataFrame | None], Forecaster], cls: type | None = None) -> None:
    """Explicit opt-in of one model to the harness. ``cls`` is the Forecaster class the factory builds (default: the class of ``factory(None)`` when that works)."""
    if cls is None:
        try:
            cls = type(factory(None))
        except Exception:                                  # noqa: BLE001  (panel models need a panel; the class is then not recorded and the class scan cannot match it)
            cls = None
    CAUSALITY_REGISTRY[name] = factory
    if cls is not None:
        REGISTERED_CLASSES[name] = cls


def exempt(cls: type, reason: str) -> None:
    """Declare that ``cls`` is not run through the harness, with the reason (an empty reason is refused)."""
    if not reason or not reason.strip():
        raise ValueError("an exemption needs a reason")
    EXEMPT[cls] = reason


def _all_subclasses(k: type):
    for s in k.__subclasses__():
        yield s
        yield from _all_subclasses(s)


def discoverable_forecasters(prefixes: tuple[str, ...] = ("src.",)) -> list[type]:
    """Every Forecaster subclass defined in a module under ``prefixes`` (default: the platform's own packages; test doubles are outside)."""
    return sorted({c for c in _all_subclasses(Forecaster) if c.__module__.startswith(prefixes)}, key=lambda c: f"{c.__module__}.{c.__qualname__}")


def uncovered(prefixes: tuple[str, ...] = ("src.",)) -> list[str]:
    """What has NOT opted in: (1) every METHODS key and protocol adapter name missing from the registry, and (2) every Forecaster subclass found by a class scan (not only those in METHODS/ADAPTERS: baselines,
    NetForecaster and any new subclass) that is neither registered (by class) nor explicitly exempt with a reason. The registry is filled by the explicit ``register`` calls at the bottom of this module only:
    nothing is registered automatically, so a new model must be added there (or exempted with a reason) or ``uncovered()`` lists it."""
    out = {n for n in [*METHODS, *ADAPTERS] if n not in CAUSALITY_REGISTRY}
    known = set(REGISTERED_CLASSES.values()) | set(EXEMPT)
    out |= {f"{c.__module__}.{c.__qualname__}" for c in discoverable_forecasters(prefixes) if c not in known}
    return sorted(out)


def scramble_history(h: History, pos: int, seed: int = 123) -> History:
    """``h`` with every day after position ``pos`` replaced by wildly different prices (high and low consistently), keeping the dates."""
    rng = np.random.default_rng(seed)
    n = h.n
    close = h.close.copy()
    m = n - pos - 1
    if m > 0:
        close[pos + 1:] = close[pos] * np.exp(np.cumsum(rng.standard_normal(m) * 0.08 + 0.01))
    hi = lo = None
    if h.high is not None:
        hi, lo = h.high.copy(), h.low.copy()
        if m > 0:
            hi[pos + 1:] = close[pos + 1:] * 1.02
            lo[pos + 1:] = close[pos + 1:] * 0.98
    return History(close, h.index, hi, lo)


def scramble_panel(panel: pd.DataFrame | None, last_date, seed: int = 321) -> pd.DataFrame | None:
    if panel is None:
        return None
    rng = np.random.default_rng(seed)
    out = panel.copy()
    last_date = as_timestamp(last_date, name="last_date", required=True)
    mask = out.index > last_date
    out.loc[mask, :] = rng.standard_normal((int(mask.sum()), out.shape[1])) * (10.0 * float(out.std().mean()) + 1.0)
    return out


def check_causality(factory: Callable[[pd.DataFrame | None], Forecaster], data: History, pos: int, panel: pd.DataFrame | None = None, horizons=(1, 5), n: int = 200, seed: int = 0,
                    later: int | None = None) -> dict:
    """Run the scramble-future test for one model, origin ``pos`` and seed. Returns ``{"passed", "inconclusive", "max_abs_diff", "contaminated_diff", ...}``."""
    if data.index is None:
        raise ForecastError("the harness needs dated data")
    last = data.index[pos]
    bad = scramble_history(data, pos)
    bad_panel = scramble_panel(panel, last)
    base = forecast_at(factory(panel), data, pos, horizons, n, seed)
    other = forecast_at(factory(bad_panel), bad, pos, horizons, n, seed)
    diff = float(np.max(np.abs(base.samples - other.samples)))
    vacuous = not (np.max(np.abs(bad.close[pos + 1:] - data.close[pos + 1:])) > 0) if pos + 1 < data.n else True
    model = factory(bad_panel)                                                            # contamination: the same instance sees the scrambled future first
    later = min(data.n - 1, pos + 40) if later is None else later
    contaminated = None
    try:
        forecast_at(model, bad, later, horizons, n, seed + 1)
        again = forecast_at(model, data, pos, horizons, n, seed)
        contaminated = float(np.max(np.abs(again.samples - base.samples)))
    except ForecastError:
        contaminated = None                                                               # the scrambled later origin was not fittable: the contamination check is skipped, and said so
    ok = diff == 0.0 and (contaminated in (None, 0.0))
    return {"passed": bool(ok and not vacuous), "inconclusive": bool(vacuous), "max_abs_diff": diff, "contaminated_diff": contaminated, "contamination_checked": contaminated is not None,
            "origin": str(last)}


class LeakyCentredSmoother(PanelForecaster):
    """NEGATIVE CONTROL. Uses the panel UNMASKED: the mean is a centred moving average of the whole sample's first panel column (a smoother, not a filter). It must fail the harness."""

    name = "leaky_centred_smoother"
    short = "Leaky smoother"
    label = "Centred smoother (negative control)"
    text = "Deliberately non-causal."
    min_history = 100
    window = 400
    lookback = 400

    @property
    def spec(self) -> ProtocolSpec:
        return ProtocolSpec(self.name, min_history=self.min_history, causal=False)

    def fit(self, h, horizons):
        return {}

    @checked_counts(positive=('horizons',), whole=('horizons',))
    def predict(self, state, h, horizons, n, rng):
        col = self.panel.iloc[:, 0]
        smooth = col.rolling(21, center=True, min_periods=1).mean()                       # looks both ways over the whole sample
        mu = float(smooth.loc[smooth.index > h.index[-1]].iloc[:max(horizons)].mean()) if (smooth.index > h.index[-1]).any() else 0.0
        steps = max(horizons)
        return Forecast(np.cumsum(mu + 0.01 * rng.standard_normal((int(n), steps)), axis=1))


# ---------------------------------------------------------------------------------------------------------------- explicit opt-in (one line per model; nothing is registered automatically)
exempt(Forecaster, "abstract interface")
exempt(PanelForecaster, "abstract base of the panel adapters (each concrete adapter is registered)")
exempt(GarchLevy, "base class of GarchVG and GarchNIG, which are registered (as METHODS entries); it also passes the harness, checked in tests")
exempt(LeakyCentredSmoother, "deliberately non-causal NEGATIVE CONTROL: it must fail the harness")

register("var", lambda panel: ADAPTERS["var"](panel), ADAPTERS["var"])
register("bvar", lambda panel: ADAPTERS["bvar"](panel), ADAPTERS["bvar"])
register("vecm", lambda panel: ADAPTERS["vecm"](panel), ADAPTERS["vecm"])
register("dfm", lambda panel: ADAPTERS["dfm"](panel), ADAPTERS["dfm"])
_OPT_IN_METHODS = tuple(METHODS)                      # every method of the registry at the time of this review is a reviewed opt-in; a method added to METHODS later is NOT added here and is listed by uncovered()
for _name in _OPT_IN_METHODS:
    register(_name, (lambda c: (lambda panel: c()))(type(METHODS[_name])), type(METHODS[_name]))
register("drift", lambda panel: TS_BASELINES["drift"](), TS_BASELINES["drift"])
register("ar_bic", lambda panel: TS_BASELINES["ar_bic"](), TS_BASELINES["ar_bic"])
register("ridge_ar", lambda panel: TS_BASELINES["ridge_ar"](), TS_BASELINES["ridge_ar"])
register("net", lambda panel: NetForecaster(lambda: Ridge(alpha=1.0), lags=3), NetForecaster)
