"""Distribution-driven allocation (MASTER_SPEC S10.0.18: feed distributions and uncertainty into the portfolio decision rather than point estimates).

``AllocConfig.forecast_kind == "distribution"`` used to read the mean of the forecast and nothing else. It now consumes the DISTRIBUTION through one of two sources, both point in time:

* ``panel`` -- a :class:`DistributionPanel`: for each decision date ``S`` joint scenarios of the ``h``-day simple return of every asset, produced by a predictive-density model (see
  :mod:`src.distributional`; :meth:`DistributionPanel.from_margins` builds one from per-asset predictive margins and a correlation with the same Gaussian-copula routine the Portfolio Construction Lab
  uses, ``distributional.portfolio.scenarios_from_forecasts``). The panel declares its horizon, the assets in order, the unit and scale, the time each row became available and the version of the model
  that made it; all of them are validated against the allocation (:meth:`DistributionPanel.validate_for`) and a mismatch is refused, never repaired.
* ``model_errors`` -- no density was supplied: the predictive distribution around the model's point forecast ``x_t`` is the empirical distribution of its own resolved errors ``y_s - x_s`` over the
  calibration window (every ``s`` whose outcome was complete at the decision, ``s <= t - lag - h``), joint across assets because an error row is one date. It is the model's track record, not a density
  model's belief; it is labelled that way in every record. Overlapping windows make the errors dependent when ``h > 1``.

What is consumed. The calibrated mean ``mu`` still comes from the forecast (calibrated against outcomes, as for a return forecast); the scenarios supply the SHAPE: ``scenarios - their mean`` are the
deviations of the mean-CVaR programme (Rockafellar and Uryasev 2000), so a distribution with the same mean and a fatter left tail gives a larger CVaR and a more defensive book. The covariance
allocators read the predictive covariance of the scenarios instead of the trailing-window covariance. Allocators that read neither (equal weight, inverse volatility) are recorded as not consuming it.

Point in time: row ``t`` reads panel row ``t`` (whose ``available_at`` must not be after the decision date) or the errors resolved by ``t``; nothing dated after the decision enters.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..utils.timeparse import as_datetime_index, refuse_naive_clock_times

MIN_SCENARIOS = 100
MAX_BYTES = 400_000_000
UNITS = ("simple_return",)
SCALES = ("decimal",)
ORIGINS = ("simulated", "historical", "replicated", "prospective")


class DistributionError(ValueError):
    """An invalid or misaligned distributional input (the allocation module re-raises it as its own ``AllocationError``)."""


@dataclass(frozen=True, eq=False)
class DistributionPanel:
    """Joint predictive scenarios of the ``horizon``-day simple return, one ``(S, n)`` block per decision date.

    ``samples[t, s, j]`` is scenario ``s`` of asset ``assets[j]`` made for the decision on ``index[t]``; ``available_at[t]`` is when that row could first have been computed (it must not be after
    ``index[t]``). ``origin`` says what kind of result this is (``simulated``, ``historical``, ``replicated`` or ``prospective``) and is carried into the log."""

    index: pd.DatetimeIndex
    assets: tuple
    horizon: int
    samples: np.ndarray
    model_version: str
    available_at: pd.DatetimeIndex
    unit: str = "simple_return"
    scale: str = "decimal"
    origin: str = "simulated"
    note: str = ""
    _hash: str = field(default="", compare=False, repr=False)

    def __post_init__(self):
        idx = as_datetime_index(self.index)
        av = as_datetime_index(self.available_at)
        assets = tuple(str(a) for a in self.assets)
        x = np.asarray(self.samples, dtype=float)
        if x.ndim != 3:
            raise DistributionError("samples must be a (dates, scenarios, assets) array")
        if x.shape[0] != len(idx) or x.shape[2] != len(assets):
            raise DistributionError(f"samples has shape {x.shape} but the panel has {len(idx)} dates and {len(assets)} assets")
        if len(assets) != len(set(assets)) or not assets:
            raise DistributionError("the assets must be a non-empty list of distinct names")
        if not idx.is_monotonic_increasing or idx.has_duplicates:
            raise DistributionError("the decision dates must be strictly increasing")
        if x.shape[1] < MIN_SCENARIOS:
            raise DistributionError(f"each decision needs at least {MIN_SCENARIOS} scenarios; {x.shape[1]} given")
        if x.nbytes > MAX_BYTES:
            raise DistributionError(f"the panel is {x.nbytes / 1e6:.0f} MB; the limit is {MAX_BYTES / 1e6:.0f} MB")
        if not np.isfinite(x).all():
            raise DistributionError("the scenarios must all be finite (a NaN or infinite return is not a distribution)")
        if (x <= -1.0).any():
            raise DistributionError("a simple return of -100% or below is not a return: the unit is a simple return over the horizon (decimal), not a log return or a percentage")
        if len(av) != len(idx):
            raise DistributionError("available_at needs one timestamp per decision date")
        if self.unit not in UNITS or self.scale not in SCALES:
            raise DistributionError(f"unit must be one of {UNITS} and scale one of {SCALES}: a distribution of log returns or of percentages is refused, not converted")
        if int(self.horizon) != self.horizon or int(self.horizon) < 1:
            raise DistributionError("horizon must be a whole number of trading days >= 1")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise DistributionError("a distribution needs a model_version (the model that made it)")
        if self.origin not in ORIGINS:
            raise DistributionError(f"origin must be one of {ORIGINS}")
        object.__setattr__(self, "index", idx)
        object.__setattr__(self, "available_at", av)
        object.__setattr__(self, "assets", assets)
        object.__setattr__(self, "samples", x)
        object.__setattr__(self, "horizon", int(self.horizon))
        object.__setattr__(self, "_hash", hashlib.sha256(np.ascontiguousarray(x).tobytes() + "|".join(assets).encode() + str(self.horizon).encode() + self.model_version.encode()).hexdigest()[:16])

    @property
    def content_hash(self) -> str:
        return self._hash

    def mean_frame(self) -> pd.DataFrame:
        """The predictive expected simple return of every asset at every decision date."""
        return pd.DataFrame(self.samples.mean(axis=1), index=self.index, columns=list(self.assets))

    def validate_for(self, score: pd.DataFrame, horizon: int, forecast_horizon: int | None = None, expect_model_version: str | None = None) -> None:
        """Refuse a panel that is not the allocation's: another horizon, other assets or another order, other dates, a row that was not yet available at its decision date, another model version."""
        if int(self.horizon) != int(horizon):
            raise DistributionError(f"the distribution is for {self.horizon} trading days but the allocation's forecast horizon is {int(horizon)}: distributions are not rescaled to another horizon")
        if forecast_horizon is not None and int(forecast_horizon) != int(self.horizon):
            raise DistributionError(f"the distribution is for {self.horizon} trading days but forecast_horizon declares {int(forecast_horizon)}")
        cols = tuple(str(c) for c in score.columns)
        if tuple(self.assets) != cols:
            same = set(self.assets) == set(cols)
            raise DistributionError("the distribution's assets are " + ("the same set in another ORDER (a column permutation would silently assign each scenario to the wrong asset); refused" if same else f"{list(self.assets)} but the allocation's are {list(cols)}"))
        if not self.index.equals(as_datetime_index(score.index)):
            raise DistributionError(f"the distribution's decision dates ({len(self.index)}) are not the allocation's ({len(score.index)}): the panel must have exactly one row per decision date")
        late = self.available_at > self.index
        if bool(late.any()):
            k = int(np.argmax(late))
            raise DistributionError(f"the distribution for {self.index[k].date()} only became available at {self.available_at[k]}: a decision cannot read a forecast made after it (look-ahead)")
        if expect_model_version is not None and str(expect_model_version) != self.model_version:
            raise DistributionError(f"the distribution was made by model {self.model_version!r} but model_version {str(expect_model_version)!r} was expected")

    def scenarios_at(self, i: int, names: list) -> np.ndarray:
        """The ``(S, len(names))`` scenarios of decision row ``i`` restricted to ``names`` (the investable assets, in the allocation's order)."""
        pos = [self.assets.index(str(a)) for a in names]
        return self.samples[i][:, pos]

    def record(self) -> dict:
        return {"source": "panel", "model_version": self.model_version, "content_hash": self.content_hash, "horizon_days": self.horizon, "unit": self.unit, "scale": self.scale, "origin": self.origin, "n_scenarios": int(self.samples.shape[1]),
                "assets": list(self.assets), "note": self.note}

    @classmethod
    def from_margins(cls, index, assets, margins_by_row: list, corr, horizon: int, model_version: str, available_at=None, n: int = 400, seed: int = 0, origin: str = "simulated", note: str = "", naive_clock: str = "refuse") -> "DistributionPanel":
        """Build a panel from per-row, per-asset single-row ``Predictive`` margins (:mod:`src.distributional.predictive`) joined by a Gaussian copula with ``corr`` (a fixed matrix, or a callable of the row
        position returning one: it must itself use only data up to that row). Uses ``distributional.portfolio.scenarios_from_forecasts``; ``available_at`` defaults to the decision date itself."""
        from ..distributional import portfolio as dpf

        if naive_clock == "refuse":
            refuse_naive_clock_times(available_at, "available_at", DistributionError)             # the strict vector gate (legacy: naive_clock='utc')
        idx = as_datetime_index(index)
        if len(margins_by_row) != len(idx):
            raise DistributionError("one list of margins per decision date is needed")
        blocks = []
        for t, margins in enumerate(margins_by_row):
            c = corr(t) if callable(corr) else corr
            try:
                blocks.append(dpf.scenarios_from_forecasts(list(margins), c, int(n), int(seed) + t))
            except ValueError as exc:
                raise DistributionError(str(exc)) from None
        return cls(idx, tuple(assets), horizon, np.stack(blocks), model_version, idx if available_at is None else as_datetime_index(available_at), origin=origin, note=note)


def predictive_covariance(dev: np.ndarray, floor: float = 1e-12) -> np.ndarray | None:
    """Covariance of the (centred) scenario deviations, with eigenvalues floored so that it is a valid positive-definite matrix; ``None`` when it is not finite."""
    if dev.shape[0] < 3:
        return None
    c = np.cov(dev, rowvar=False)
    c = np.atleast_2d(c)
    if not np.isfinite(c).all():
        return None
    vals, vecs = np.linalg.eigh((c + c.T) / 2.0)
    scale = max(float(vals.max()), floor)
    vals = np.maximum(vals, floor * scale + floor)
    return (vecs * vals) @ vecs.T


def tail_summary(dev: np.ndarray, w: np.ndarray, alpha: float) -> dict:
    """VaR and CVaR of the book's deviation from its mean at level ``alpha`` (loss positive), and the skewness, over the scenarios: what the allocation saw of the tail."""
    r = dev @ w
    k = max(1, int(math.ceil((1.0 - alpha) * len(r))))
    srt = np.sort(r)
    sd = float(r.std(ddof=1)) if len(r) > 2 else float("nan")
    skew = float(np.mean(((r - r.mean()) / sd) ** 3)) if sd and np.isfinite(sd) and sd > 0 else float("nan")
    return {"alpha": alpha, "var": float(-srt[k - 1]), "cvar": float(-srt[:k].mean()), "sd": sd, "skewness": skew}
