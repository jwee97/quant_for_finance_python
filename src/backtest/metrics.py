"""Performance metrics (Ch. 22 §22.2.5).

Conventions fixed once, here, so that every table in the project is
comparable:

* Annualisation uses 252 trading days.
* CAGR is geometric, from the compounded equity curve, not ``mean * 252``.
  The gap between the two is itself informative (volatility drag).
* Sharpe ratios are excess of the configured risk-free series when one is
  supplied, and explicitly labelled "naive" when it is not.
* Sortino uses downside deviation about zero, not about the mean.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT

import numpy as np
import pandas as pd
from scipy import stats

from ..features.returns import FLAT, cumulative_returns, drawdown, max_drawdown
from ..utils.dates import TRADING_DAYS_PER_YEAR, year_fraction

ANN = TRADING_DAYS_PER_YEAR


def cagr(returns: pd.Series, periods_per_year: int = ANN) -> float:
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    curve = cumulative_returns(clean)
    years = year_fraction(clean.index)
    if not np.isfinite(years) or years <= 0:
        years = len(clean) / periods_per_year
    if curve.iloc[-1] <= 0.0:                                                    # the account was lost: -100% a year, not the NaN of a negative number to a fractional power
        return -1.0
    return float(curve.iloc[-1] ** (1.0 / years) - 1.0)


def annualised_volatility(returns: pd.Series, periods_per_year: int = ANN) -> float:
    spread = returns.dropna().std(ddof=1)
    return 0.0 if spread <= FLAT else float(spread * np.sqrt(periods_per_year))                  # a series that never moves has no volatility, not 1e-17


@checked_counts(positive=('periods_per_year',))
def sharpe_ratio(returns: pd.Series, risk_free: pd.Series | float = 0.0,
                 periods_per_year: int = ANN) -> float:
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    excess = clean - (risk_free.reindex(clean.index).fillna(0.0) if isinstance(risk_free, pd.Series)
                      else risk_free / periods_per_year)
    vol = excess.std(ddof=1)
    return float(excess.mean() / vol * np.sqrt(periods_per_year)) if vol > FLAT else float("nan")


def downside_deviation(returns: pd.Series, target: float = 0.0) -> float:
    """The root of the mean squared shortfall below ``target``, the mean taken over EVERY observation: ``sqrt(mean(min(r - target, 0)^2))``, the second lower partial moment (Sortino and van der Meer 1991;
    Sortino and Price 1994). A day at or above the target contributes a zero, it is not left out: leaving it out measures how bad a bad day is, not how much downside the series has, and overstates the
    deviation by ``sqrt(days / losing days)``, about 1.4 for a series that loses on half its days."""
    clean = returns.dropna().to_numpy(dtype=float)
    return float(np.sqrt(np.mean(np.minimum(clean - target, 0.0) ** 2))) if len(clean) else float("nan")


def sortino_ratio(returns: pd.Series, target: float = 0.0, periods_per_year: int = ANN) -> float:
    """Mean return above ``target`` (per period) over the downside deviation, annualised. Not a number for a series that never falls below the target (there is no downside to divide by)."""
    clean = returns.dropna()
    if len(clean) < 2:
        return float("nan")
    downside_dev = downside_deviation(clean, target)
    return float((clean.mean() - target) / downside_dev * np.sqrt(periods_per_year)) if downside_dev > FLAT else float("nan")


def calmar_ratio(returns: pd.Series, periods_per_year: int = ANN) -> float:
    drop = abs(max_drawdown(cumulative_returns(returns.dropna()), 1.0))
    return float(cagr(returns, periods_per_year) / drop) if drop > 1e-12 else float("nan")


def omega_ratio(returns: pd.Series, threshold: float = 0.0) -> float:
    clean = returns.dropna() - threshold
    gains, losses = clean[clean > 0].sum(), -clean[clean < 0].sum()
    return float(gains / losses) if losses > 1e-12 else float("nan")


def value_at_risk(returns: pd.Series, alpha: float = 0.95) -> float:
    """Historical VaR as a positive loss number."""
    clean = returns.dropna()
    return float(-np.quantile(clean, 1.0 - alpha)) if len(clean) else float("nan")


def conditional_value_at_risk(returns: pd.Series, alpha: float = 0.95) -> float:
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    cutoff = np.quantile(clean, 1.0 - alpha)
    tail = clean[clean <= cutoff]
    return float(-tail.mean()) if len(tail) else float("nan")


def tail_ratio(returns: pd.Series, quantile: float = 0.05) -> float:
    clean = returns.dropna()
    lower = abs(np.quantile(clean, quantile))
    upper = abs(np.quantile(clean, 1.0 - quantile))
    return float(upper / lower) if lower > 1e-12 else float("nan")


def performance_summary(returns: pd.Series, risk_free: pd.Series | float = 0.0,
                        turnover: pd.Series | None = None, costs: pd.Series | None = None,
                        benchmark: pd.Series | None = None, periods_per_year: int = ANN,
                        label: str = "") -> dict:
    """The standard metric block used in every comparison table."""
    clean = returns.dropna()
    if clean.empty:
        return {}
    curve = cumulative_returns(clean)
    dd = drawdown(curve, 1.0)                                                       # the starting capital is the first peak
    vol = annualised_volatility(clean, periods_per_year)
    # The third and fourth moments are undefined for a constant series, and
    # scipy warns about catastrophic cancellation rather than returning NaN.
    dispersed = float(clean.std(ddof=1)) > FLAT

    out = {
        "start": clean.index[0].date().isoformat(),
        "end": clean.index[-1].date().isoformat(),
        "n_obs": int(len(clean)),
        "cagr": cagr(clean, periods_per_year),
        "ann_return_arith": float(clean.mean() * periods_per_year),
        "ann_vol": vol,
        "sharpe": sharpe_ratio(clean, risk_free, periods_per_year),
        "sortino": sortino_ratio(clean, 0.0, periods_per_year),
        "calmar": calmar_ratio(clean, periods_per_year),
        "omega": omega_ratio(clean),
        "max_drawdown": float(dd.min()),
        "max_drawdown_date": dd.idxmin().date().isoformat(),
        "time_underwater_share": float((dd < -1e-12).mean()),
        "hit_rate": float((clean > 0).mean()),
        "best_day": float(clean.max()),
        "worst_day": float(clean.min()),
        "skew": float(stats.skew(clean, bias=False)) if dispersed else float("nan"),
        "excess_kurtosis": float(stats.kurtosis(clean, bias=False)) if dispersed else float("nan"),
        "var_95": value_at_risk(clean, 0.95),
        "cvar_95": conditional_value_at_risk(clean, 0.95),
        "tail_ratio": tail_ratio(clean),
        "total_return": float(curve.iloc[-1] - 1.0),
    }
    if label:
        out["label"] = label
    if turnover is not None:
        aligned = turnover.reindex(clean.index).fillna(0.0)
        out["ann_turnover"] = float(aligned.mean() * periods_per_year)
    if costs is not None:
        aligned = costs.reindex(clean.index).fillna(0.0)
        out["ann_cost_drag"] = float(aligned.mean() * periods_per_year)
    if benchmark is not None:
        bench = benchmark.reindex(clean.index).dropna()
        common = clean.index.intersection(bench.index)
        if len(common) > 30:
            active = clean.loc[common] - bench.loc[common]
            tracking = active.std(ddof=1) * np.sqrt(periods_per_year)
            out["tracking_error"] = float(tracking)
            out["information_ratio"] = float(active.mean() * periods_per_year / tracking) if tracking > FLAT else np.nan
            beta_denominator = float(bench.loc[common].var(ddof=1))
            beta = float(clean.loc[common].cov(bench.loc[common]) / beta_denominator) if beta_denominator > FLAT ** 2 else np.nan
            out["beta_to_benchmark"] = beta
            out["alpha_ann"] = float((clean.loc[common].mean() - beta * bench.loc[common].mean()) * periods_per_year)
    return out


def comparison_table(strategies: dict[str, pd.Series], risk_free: pd.Series | float = 0.0,
                     benchmark: pd.Series | None = None, periods_per_year: int = ANN) -> pd.DataFrame:
    rows = {name: performance_summary(series, risk_free, benchmark=benchmark,
                                      periods_per_year=periods_per_year)
            for name, series in strategies.items()}
    return pd.DataFrame({k: v for k, v in rows.items() if v}).T


@checked_counts(non_negative=('window',), whole=('window',))
@checked_counts(finite=('window',), maximum={'window': MAX_COUNT})
def rolling_sharpe(returns: pd.Series, window: int = 252, periods_per_year: int = ANN) -> pd.Series:
    mean = returns.rolling(window, min_periods=max(window // 2, 40)).mean()
    vol = returns.rolling(window, min_periods=max(window // 2, 40)).std(ddof=1)
    return (mean / vol.where(vol > FLAT)) * np.sqrt(periods_per_year)


@checked_counts(non_negative=('window',), whole=('window',))
@checked_counts(finite=('window',), maximum={'window': MAX_COUNT})
def rolling_volatility(returns: pd.Series, window: int = 63, periods_per_year: int = ANN) -> pd.Series:
    return returns.rolling(window, min_periods=max(window // 2, 20)).std(ddof=1) * np.sqrt(periods_per_year)


def annual_returns(returns: pd.Series) -> pd.Series:
    """Calendar-year returns: the table a reader checks first."""
    grouped = returns.dropna().groupby(returns.dropna().index.year)
    return grouped.apply(lambda block: float((1.0 + block).prod() - 1.0))


def monthly_return_table(returns: pd.Series) -> pd.DataFrame:
    clean = returns.dropna()
    monthly = clean.groupby([clean.index.year, clean.index.month]).apply(
        lambda block: float((1.0 + block).prod() - 1.0)
    )
    monthly.index.names = ["year", "month"]
    return monthly.unstack("month")


def deflated_sharpe_ratio(observed_sharpe: float, n_trials: int, n_obs: int,
                          skew: float = 0.0, kurtosis: float = 3.0,
                          periods_per_year: int = ANN, trial_sharpe_variance: float | None = None) -> float:
    """Probability that a Sharpe ratio survives the number of trials run.

    The benchmark is the expected maximum of ``n_trials`` Sharpe ratios of no skill, ``sqrt(V) ((1 - g) Z^-1(1 - 1/N) + g Z^-1(1 - 1/(N e)))`` (Bailey and Lopez de Prado 2014, equation 7), where ``V``
    is the variance of the trials' per-period Sharpe ratios. Give that variance as ``trial_sharpe_variance`` when the trials' Sharpe ratios are known (``stats.inference.deflated_sharpe_ratio`` takes them
    directly). Without it ``V`` is taken to be ``1 / n_obs``, the sampling variance of a Sharpe ratio whose true value is zero. That is an APPROXIMATION of the paper's formula: it treats the trials as
    independent, and trials that are variations of one idea are correlated and spread less, so it sets the bar higher than the exact form would (it errs toward rejecting).

    Bailey and Lopez de Prado. The intuition is the one Ch. 22 §22.2.4 keeps
    returning to: if you tried 72 parameter combinations, the best one is
    expected to look good even when none of them is. This converts the
    observed Sharpe ratio into the probability that it exceeds what selection
    alone would have produced.
    """
    if n_trials < 1 or n_obs < 10 or not np.isfinite(observed_sharpe):
        return float("nan")
    euler = 0.5772156649015329
    # Expected maximum Sharpe ratio from n_trials independent noise strategies. One trial has nothing to be selected from, so its expected maximum is zero: the formula would put it at minus infinity
    # (the normal quantile of 0), which made every strategy tried once "certain" to survive, a negative Sharpe ratio included.
    if n_trials < 2:
        expected_max = 0.0
    else:
        quantile_a = stats.norm.ppf(1.0 - 1.0 / n_trials)
        quantile_b = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        expected_max = (1.0 - euler) * quantile_a + euler * quantile_b

    sr = observed_sharpe / np.sqrt(periods_per_year)      # per-period
    spread = np.sqrt(trial_sharpe_variance) if trial_sharpe_variance is not None else 1.0 / np.sqrt(n_obs)
    threshold = expected_max * spread                     # per-period benchmark
    variance = (1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr ** 2) / (n_obs - 1)
    if variance <= 0:
        return float("nan")
    return float(stats.norm.cdf((sr - threshold) / np.sqrt(variance)))


def probabilistic_sharpe_ratio(observed_sharpe: float, benchmark_sharpe: float, n_obs: int,
                               skew: float = 0.0, kurtosis: float = 3.0,
                               periods_per_year: int = ANN) -> float:
    """Probability that the true Sharpe ratio exceeds ``benchmark_sharpe``."""
    if n_obs < 10 or not np.isfinite(observed_sharpe):
        return float("nan")
    sr = observed_sharpe / np.sqrt(periods_per_year)
    benchmark = benchmark_sharpe / np.sqrt(periods_per_year)
    variance = (1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr ** 2) / (n_obs - 1)
    if variance <= 0:
        return float("nan")
    return float(stats.norm.cdf((sr - benchmark) / np.sqrt(variance)))
