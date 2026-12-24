"""Execution: turning target weights into a held book (spec §21).

The information timeline this module enforces::

    information available through t
              |
              v      signal computed from data <= t
        weights decided at t
              |
              v      signal_lag trading days
        book is HELD from t + lag
              |
              v
        return over (t+lag, t+lag+1] accrues to that book

``apply_execution_lag`` is the single place this shift happens. Any other
module that shifts weights in time is a bug waiting to be found by
``validation.leakage``.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts, MAX_COUNT

import numpy as np
import pandas as pd

from ..utils.dates import rebalance_dates
from src.utils.timeparse import as_datetime_index


@checked_counts(non_negative=('lag',), whole=('lag',))
@checked_counts(finite=('lag',), maximum={'lag': MAX_COUNT})
def apply_execution_lag(weights: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """Shift target weights forward by ``lag`` trading days.

    ``lag=1`` means a weight decided using data through the close of day t is
    held from the close of day t+1 onwards, so it earns the return of day
    t+2 first. That is deliberately conservative: it assumes you cannot
    trade the close you measured.
    """
    if lag < 0:
        raise ValueError("execution lag cannot be negative")
    if lag == 0:
        return weights.copy()
    return weights.shift(lag)


def restrict_to_rebalances(weights: pd.DataFrame, index: pd.DatetimeIndex,
                           frequency: str = "monthly") -> pd.DataFrame:
    """Keep target weights only on rebalance dates; hold in between.

    Returns a frame with targets on rebalance dates and NaN elsewhere, which
    ``drift_weights`` then fills according to how the book actually evolves.
    """
    out = pd.DataFrame(np.nan, index=index, columns=weights.columns)
    if str(frequency).lower() == "on_change":                                   # event-driven: trade only on a day whose (lagged) target differs from the previous day's, so a decision policy that
        known = weights.notna().any(axis=1)                                     # holds a position trades when it decides to, and the book drifts with prices in between
        moved = (weights.fillna(0.0) - weights.shift(1).fillna(0.0)).abs().max(axis=1) > 1e-12
        common = weights.index[(known & moved).to_numpy()].intersection(index)
        out.loc[common] = weights.loc[common]
        return out
    marks = rebalance_dates(index, frequency)
    common = marks.intersection(weights.index)
    out.loc[common] = weights.loc[common]
    return out


def drift_weights(targets: pd.DataFrame, returns: pd.DataFrame, return_pre_trade: bool = False, basis: str = "gross"):
    """Evolve the book between rebalances with realised asset returns.

    A portfolio set to 25/25/25/25 does not stay there: the winners grow. This
    is not a detail. Ignoring drift and re-imposing target weights every day
    silently assumes a daily rebalance and charges none of its turnover, which
    is one of the easiest ways to manufacture a costless strategy.

    ``targets`` carries target weights on rebalance dates and NaN elsewhere.

    Timing, stated exactly. ``held[t]`` is the book IN FORCE AT THE CLOSE of day
    ``t``. On a rebalance row it is the target (struck at that close, so it has
    NOT earned that day's return). On any other row it is the previous close's
    book after day ``t``'s return has been earned, renormalised to keep gross
    exposure. The book that earns day ``t+1`` is therefore ``held[t]``, which
    is how the engine uses it. With ``return_pre_trade=True`` the second value
    is the book at each close BEFORE trading, i.e. after that day's drift: the
    thing a rebalance actually trades against.

    ``basis`` is how the book is re-expressed as weights after a day's return:

    * ``"gross"`` (the default, and what every saved result was made with): grow each position by its return and rescale so that the sum of absolute weights is what it was. Exact for a fully invested long-only
      book; for a book with cash or leverage it quietly keeps the gross exposure at its target every day, which trades the book back every day at no cost and with no turnover.
    * ``"equity"``: grow each position by its return and divide by the growth of equity, ``1 + sum(w r)`` (cash earns nothing). This is what an account does when nothing is traded, and what the ledger records; a
      book with 50% in an asset drifts to 50.5% after a rise, and a 1.5x book to a little less than 1.5 after a rise. A day on which equity would be wiped out (growth at or below zero) ends the book.

    (An earlier version grew the book by day ``t``'s return when stepping to
    ``t+1``, which both applied the rebalance day's return to a book that never
    held through it and left every later row one day stale. The size of the
    effect on the Generation 1 results is measured and recorded in the
    Generation 2 report, not asserted here.)
    """
    columns = targets.columns
    index = targets.index
    ret = returns.reindex(index).reindex(columns=columns).fillna(0.0).to_numpy(dtype=float)
    target_values = targets.to_numpy(dtype=float)

    held = np.full_like(target_values, np.nan)
    pre = np.full_like(target_values, np.nan)
    current = None
    for i in range(len(index)):
        if current is not None:
            grown = current * (1.0 + ret[i])
            if basis == "equity":
                growth = 1.0 + float((current * ret[i]).sum())
                current = grown / growth if growth > 1e-12 else np.zeros_like(grown)
            else:
                total = np.abs(grown).sum()
                # Preserve gross exposure: drift changes relative weights, not leverage.
                gross = np.abs(current).sum()
                current = grown * (gross / total) if total > 1e-12 else grown
            pre[i] = current
        row = target_values[i]
        if np.isfinite(row).any():
            current = np.nan_to_num(row, nan=0.0)
        if current is None:
            continue
        held[i] = current
    held_frame = pd.DataFrame(held, index=index, columns=columns)
    if return_pre_trade:
        return held_frame, pd.DataFrame(pre, index=index, columns=columns)
    return held_frame


@checked_counts(non_negative=('lag',), whole=('lag',))
@checked_counts(finite=('lag',), maximum={'lag': MAX_COUNT})
def build_held_weights(targets: pd.DataFrame, returns: pd.DataFrame, frequency: str = "monthly",
                       lag: int = 1, drift: bool = True, drift_basis: str = "gross") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full execution pipeline: lag, restrict to rebalances, drift.

    Returns ``(held, traded)`` where ``held`` is the book in force on each
    date and ``traded`` is the weight change actually executed, which is what
    the cost model charges for.
    """
    lagged = apply_execution_lag(targets, lag)
    scheduled = restrict_to_rebalances(lagged, as_datetime_index(targets.index), frequency)

    if drift:
        held, pre_trade = drift_weights(scheduled, returns, return_pre_trade=True, basis=drift_basis)
    else:
        held = scheduled.ffill()
        pre_trade = held.shift(1)

    # Traded = target on a rebalance date minus what had drifted into the book
    # by that close.
    traded = pd.DataFrame(0.0, index=held.index, columns=held.columns)
    rebalanced = scheduled.notna().any(axis=1)
    traded.loc[rebalanced] = (held.loc[rebalanced] - pre_trade.loc[rebalanced].fillna(0.0))
    first_valid = held.dropna(how="all").index
    if len(first_valid):
        traded.loc[first_valid[0]] = held.loc[first_valid[0]].fillna(0.0)
    return held, traded


@checked_counts(positive=('lookback',), whole=('lookback',))
@checked_counts(finite=('lookback',), maximum={'lookback': MAX_COUNT})
def vol_target_scaling(weights: pd.DataFrame, returns: pd.DataFrame, target_vol: float | pd.Series = 0.10,
                       lookback: int = 63, max_leverage: float = 1.5,
                       periods_per_year: int = 252) -> tuple[pd.DataFrame, pd.Series]:
    """Scale the whole book so its forecast volatility matches a target (a number, or a series with one level for each date, as a regime policy gives).

    The forecast uses the covariance of returns up to and including ``t``
    only, applied to the weights held at ``t``; the scalar is then lagged by
    one day before use, so nothing here can see the volatility of the day it
    is sizing. The scalar is the target over the realised volatility of the
    book's last ``lookback`` daily returns, at most ``max_leverage`` and 1
    until there are enough of them (half the window, at least twenty, and
    never more than the window). A day on which the book earned nothing known
    is left out of the window and does not count as a day of zero return.
    """
    aligned = returns.reindex(weights.index).reindex(columns=weights.columns)
    portfolio = (weights.shift(1) * aligned).sum(axis=1, min_count=1)                    # a day on which the book earned nothing known is not a day of zero return: it is left out of the window
    realised = portfolio.rolling(lookback, min_periods=min(lookback, max(lookback // 2, 20))).std(ddof=1) \
        * np.sqrt(periods_per_year)
    target = target_vol.reindex(weights.index) if isinstance(target_vol, pd.Series) else target_vol
    scalar = (target / realised.replace(0.0, np.nan)).clip(upper=max_leverage).shift(1)
    scalar = scalar.fillna(1.0)
    return weights.mul(scalar, axis=0), scalar
