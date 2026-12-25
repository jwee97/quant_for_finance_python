"""Shared input validators of the econometric entry points (Wave 4c).

``check_time_index`` is the one monotonic-index validator: ``fit_arima``, ``rolling_forecasts``, ``fit_garch`` and ``fit_var`` all treat POSITION as time, so a descending, shuffled or duplicated
``DatetimeIndex`` would silently use later calendar rows to forecast earlier dates. Such an index is refused (never silently sorted: the caller decides which duplicate wins).
"""

from __future__ import annotations

import pandas as pd


def check_time_index(obj, what: str = "series") -> None:
    """Refuse a non-strictly-increasing Datetime, Period or Timedelta index (a plain integer or range index is positional and passes)."""
    ix = getattr(obj, "index", None)
    if isinstance(ix, (pd.DatetimeIndex, pd.PeriodIndex, pd.TimedeltaIndex)):
        if ix.isna().any():
            raise ValueError(f"the {what} index contains missing dates")
        if not ix.is_monotonic_increasing or not ix.is_unique:
            raise ValueError(f"the {what} index must be strictly increasing and unique: a descending, shuffled or duplicated time index would let later rows inform earlier dates (sort it explicitly first)")


def refuse_interior_gaps(y: pd.Series, what: str = "series") -> None:
    """Refuse missing values BETWEEN observed values (leading and trailing NaN are trimmed by the callers): dropping interior gaps and treating the survivors as contiguous misstates the likelihood."""
    v = y.to_numpy(dtype=float)
    ok = ~pd.isna(v)
    if ok.any():
        first, last = ok.argmax(), len(ok) - ok[::-1].argmax()
        if not ok[first:last].all():
            raise ValueError(f"the {what} has missing values inside the sample; marginalising gaps is not supported in the fit API, fill or split the series explicitly")


def refuse_interior_gaps_frame(d: pd.DataFrame, what: str = "data") -> None:
    """Refuse a row with any missing value BETWEEN the first and last fully observed rows (lags would otherwise be built across the hole)."""
    ok = ~d.isna().any(axis=1).to_numpy()
    if ok.any():
        first, last = ok.argmax(), len(ok) - ok[::-1].argmax()
        if not ok[first:last].all():
            raise ValueError(f"the {what} has missing rows inside the sample; lags would be built across the hole. Fill or split the sample explicitly")
