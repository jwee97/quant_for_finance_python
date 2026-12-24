"""The economics of an alpha: turnover, break-even transaction costs and capacity (MASTER_SPEC 13: alpha turnover, break-even transaction costs, alpha capacity).

The book. :func:`signal_book` turns a signal panel into dollar-neutral weights ``w = z / sum|z|`` (gross exposure 1, ``z`` the demeaned (or rank-demeaned) signal of the date), earns the next period's
return, and records the TRADED NOTIONAL ``sum |w_t - w_{t-1}|`` (purchases plus sales, as a fraction of the gross book, before any drift correction; key ``turnover``) and the ONE-WAY turnover ``0.5 * sum |dw|`` (key
``turnover_one_way``). Two conventions are in use and they differ by a factor 2: the AR(1) closed form below and the promotion policy's turnover cap speak of one-way turnover; a proportional cost ``c`` "per unit
traded" is paid on every traded dollar, a purchase and a sale alike, so a period costs ``c * sum|dw|`` = ``2 c`` times the one-way turnover (that is what break-even cost and capacity use).

**Turnover.** :func:`turnover_report` adds the signal's rank autocorrelation and the implied half-life of a position. For a z-scored signal whose cross-sectional standardised values follow an AR(1) with coefficient
``phi`` per period the one-way turnover of the gross-1 book is ``sqrt((1 - phi)/2)``: the change of a standardised normal value has standard deviation ``sqrt(2(1-phi))``, its mean absolute value is that times
``sqrt(2/pi)``, and the normalising ``sum|z| = N sqrt(2/pi)`` cancels the factor; one half for one-way. (``phi = 0``: 0.707, a full reshuffle.) The test suite checks it by simulation.

**Break-even cost.** With gross return ``g_t`` and TRADED notional ``tau_t = sum|dw_t|`` per period, the net return at a proportional cost ``c`` per unit of notional traded (each purchase and each sale pays it) is
``g_t - c tau_t``; its mean is zero at ``c* = mean(g) / mean(tau)``, a cost per traded dollar (a round trip costs ``2 c*``). :func:`breakeven_cost` gives ``c*`` with a block bootstrap interval, the cost at which the net t statistic (HAC) falls to a chosen level, and the net Sharpe ratio on a grid of costs.

**Capacity, closed form.** With annual gross alpha ``g`` (as a share of capital), annual TRADED notional ``T`` (purchases plus sales, multiples of capital; twice the one-way turnover), a linear cost ``c`` and a square-root impact cost per unit traded
``kappa sqrt(A)`` (capital ``A``; the square-root law of market impact, cost per unit traded ``k sigma sqrt(Q/ADV)`` with ``Q`` proportional to ``A``), the net return is ``net(A) = g - T (c + kappa sqrt(A))``. Then

    break-even capital         ``A0 = ((g/T - c)/kappa)^2``  (net return zero),
    capital at net share ``f``  ``A_f = ((g(1-f)/T - c)/kappa)^2``  (net = f g),
    profit-maximising capital  ``A* = ((g - T c)/(1.5 T kappa))^2``  (maximises ``A net(A)``: ``d/dA`` gives ``sqrt(A) = (g - Tc)/(1.5 T kappa)``).

All are exact for this model, which is an ASSUMPTION about costs (the impact coefficient is a hypothesis, not estimated from data the platform holds), and the result is only as good as ``kappa``.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts, MAX_COUNT, MAX_REPLICATIONS

import numpy as np
import pandas as pd

from ..models.regression import cross_sectional_ic
from . import ic as icm
from .signal_eval import block_bootstrap_indices


@checked_counts(non_negative=('lag',), whole=('lag',))
@checked_counts(finite=('lag',), maximum={'lag': MAX_COUNT})
def signal_book(signal: pd.DataFrame, returns: pd.DataFrame, lag: int = 1, scheme: str = "zscore") -> dict:
    """Dollar-neutral gross-1 weights from the signal and the book's gross return, traded notional (``turnover``: ``sum|dw|``) and one-way turnover (``turnover_one_way``: half of it). ``returns[t]`` is the return earned over date ``t``; the weights held over date ``t`` are those formed from
    the signal known at ``t - lag`` (``lag >= 1``: nothing known at ``t`` is traded on ``t``'s return). ``scheme``: ``zscore`` (weights proportional to the demeaned signal) or ``rank`` (to its
    rank-demeaned value)."""
    if lag < 1:
        raise ValueError("lag must be at least 1: a signal known at the close of t cannot earn the return of t")
    if scheme not in ("zscore", "rank"):
        raise ValueError("scheme must be 'zscore' or 'rank'")
    S = signal.reindex(index=returns.index, columns=returns.columns)
    base = S.rank(axis=1) if scheme == "rank" else S
    z = base.sub(base.mean(axis=1), axis=0)
    gross_abs = z.abs().sum(axis=1).replace(0, np.nan)
    w = z.div(gross_abs, axis=0).shift(lag)
    gross = (w * returns).sum(axis=1, min_count=1)
    traded = w.diff().abs().sum(axis=1, min_count=1)
    valid = w.notna().any(axis=1)
    traded = traded[valid].dropna()
    return {"weights": w, "gross": gross[valid].dropna(), "turnover": traded, "turnover_one_way": 0.5 * traded}


@checked_counts(non_negative=('lag',), whole=('lag',))
@checked_counts(finite=('lag',), maximum={'lag': MAX_COUNT})
def turnover_report(signal: pd.DataFrame, returns: pd.DataFrame, lag: int = 1, scheme: str = "zscore", periods_per_year: float = 252.0) -> dict:
    """Turnover of the signal's book and of the signal itself: mean one-way turnover per period and per year, its by-year path, the rank autocorrelation at lags 1, 5, 21 and the half-life of a position
    ``ln(1/2)/ln(phi)`` and the AR(1)-implied turnover ``sqrt((1-phi)/2)`` to compare with the measured one. ``phi`` is the AR(1) coefficient implied by the lag-1 RANK autocorrelation ``rho_S`` under a
    bivariate normal: ``rho_S = (6/pi) asin(phi/2)``, so ``phi = 2 sin(pi rho_S / 6)`` (using ``rho_S`` itself is about 5% high / 10% short at ``phi = 0.9``). One-way turnover is reported (half the traded
    notional ``traded_per_period``)."""
    book = signal_book(signal, returns, lag, scheme)
    tau = book["turnover_one_way"]
    ac = {}
    for k in (1, 5, 21):
        a = cross_sectional_ic(signal, signal.shift(-k), "spearman", 5).dropna()
        ac[k] = float(a.mean()) if len(a) else float("nan")
    r1 = float(2.0 * np.sin(np.pi * ac[1] / 6.0)) if np.isfinite(ac[1]) else float("nan")       # AR(1) coefficient implied by the rank autocorrelation
    half = float(np.log(0.5) / np.log(r1)) if np.isfinite(r1) and 0 < r1 < 1 else (float("inf") if np.isfinite(r1) and r1 >= 1 else float("nan"))
    by_year = tau.groupby(tau.index.year).mean() * periods_per_year
    return {"turnover_per_period": float(tau.mean()), "turnover_per_year": float(tau.mean() * periods_per_year), "by_year": by_year, "rank_autocorrelation": ac, "position_half_life": half,
            "ar1_implied_turnover": float(np.sqrt((1 - r1) / 2)) if np.isfinite(r1) and r1 < 1 else float("nan"), "implied_ar1_coefficient": r1, "traded_per_period": float(2 * tau.mean()),
            "traded_per_year": float(2 * tau.mean() * periods_per_year), "n": int(len(tau)), "series": tau, "scheme": scheme, "lag": int(lag)}


@checked_counts(positive=('horizon',), whole=('horizon',))
@checked_counts(positive=('n_boot',), whole=('n_boot',), maximum={'n_boot': MAX_REPLICATIONS})
def breakeven_cost(gross: pd.Series, turnover: pd.Series, periods_per_year: float = 252.0, t_target: float = 2.0, horizon: int = 1, n_boot: int = 300, seed: int = 0,
                   grid_bps=(0, 1, 2, 5, 10, 20, 50)) -> dict:
    """The proportional cost per unit of notional traded that wipes out the alpha. ``turnover`` is the TRADED notional per period (``sum|dw|``, purchases plus sales: ``signal_book(...)["turnover"]``, NOT the
    one-way half), and every traded dollar pays the cost, so a round trip pays it twice.

    ``breakeven_bps``: ``1e4 mean(g) / mean(tau)``; ``ci95_bootstrap_bps``: circular block bootstrap of the ratio (blocks ``max(horizon, 10)``); ``cost_for_t_bps``: the largest cost at which the HAC t statistic of the
    net mean stays at least ``t_target`` (found by bisection; ``None`` when even zero cost does not reach it); ``grid``: annualised net return, Sharpe ratio and HAC t at each cost in ``grid_bps``."""
    both = pd.concat([gross.rename("g"), turnover.rename("tau")], axis=1).dropna()
    if len(both) < 60:
        raise ValueError("need at least 60 dates with both a gross return and a turnover")
    g, tau = both["g"].to_numpy(), both["tau"].to_numpy()
    if tau.mean() <= 0:
        raise ValueError("the book never trades: turnover is zero")
    lags = max(int(horizon) - 1, 0)
    be = float(g.mean() / tau.mean())
    rng = np.random.default_rng(seed)
    bs = []
    n = len(g)
    for _ in range(int(n_boot)):
        ix = block_bootstrap_indices(n, max(int(horizon), 10), rng)
        m = tau[ix].mean()
        bs.append(g[ix].mean() / m if m > 0 else np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])

    def tstat(c):
        net = g - c * tau
        se = icm._newey_west_se(net, lags)
        return float(net.mean() / se) if se > 0 else float("nan")

    cost_t = None
    if tstat(0.0) >= t_target:
        a, b = 0.0, max(be, 1e-12)
        for _ in range(60):
            mid = 0.5 * (a + b)
            if tstat(mid) >= t_target:
                a = mid
            else:
                b = mid
        cost_t = 1e4 * a
    rows = {}
    for c in grid_bps:
        net = g - c * 1e-4 * tau
        sd = net.std(ddof=1)
        rows[float(c)] = {"ann_return": float(net.mean() * periods_per_year), "sharpe": float(net.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else float("nan"), "t_hac": tstat(c * 1e-4)}
    return {"breakeven_bps": 1e4 * be, "ci95_bootstrap_bps": (1e4 * float(lo), 1e4 * float(hi)), "cost_for_t_bps": cost_t, "t_target": float(t_target), "gross_ann_return": float(g.mean() * periods_per_year),
            "traded_per_year": float(tau.mean() * periods_per_year), "grid": pd.DataFrame(rows).T.rename_axis("cost_bps"), "n": int(n)}


def capacity_closed_form(gross_alpha: float, turnover: float, linear_cost: float, kappa: float, floor_share: float = 0.5) -> dict:
    """Exact capacity under ``net(A) = g - T (c + kappa sqrt(A))`` (see the module docstring). ``gross_alpha`` ``g`` (share of capital) and ``turnover`` ``T`` (the TRADED notional, purchases plus sales, in multiples of
    capital: the sum of absolute weight changes, twice the one-way turnover) are per year,
    ``linear_cost`` ``c`` per unit traded, ``kappa`` the impact coefficient in the same units per sqrt(capital). Returns ``A0`` (net zero), ``A_floor`` (net = ``floor_share`` of gross), ``A_star`` (maximum profit
    in currency) and the net return and profit at each. ``None`` entries mean the alpha does not survive the linear cost even at zero capital."""
    g, T, c, k = float(gross_alpha), float(turnover), float(linear_cost), float(kappa)
    if T <= 0 or k <= 0 or g <= 0:
        raise ValueError("gross alpha, turnover and kappa must be positive")
    if not 0 < floor_share < 1:
        raise ValueError("floor_share must lie in (0, 1)")
    if g - T * c <= 0:
        return {"A0": None, "A_floor": None, "A_star": None, "note": "the linear cost alone exceeds the gross alpha: no capacity at any size", "net_at_zero": g - T * c}

    def net(A):
        return g - T * (c + k * np.sqrt(A))

    A0 = ((g / T - c) / k) ** 2
    A_f = ((g * (1 - floor_share) / T - c) / k) ** 2 if g * (1 - floor_share) / T - c > 0 else 0.0
    A_s = ((g - T * c) / (1.5 * T * k)) ** 2
    return {"A0": float(A0), "A_floor": float(A_f), "A_star": float(A_s), "net_at_A_floor": float(net(A_f)), "net_at_A_star": float(net(A_s)), "profit_at_A_star": float(A_s * net(A_s)),
            "net_at_zero": g - T * c, "floor_share": float(floor_share)}


@checked_counts(positive=('trading_days',))
def kappa_from_market(sigma_daily: float, adv: float, turnover_per_year: float, impact_coefficient: float = 1.0, trading_days: float = 252.0) -> float:
    """``kappa`` of the square-root law for a book TRADING (purchases plus sales) ``turnover_per_year`` multiples of its capital a year in a universe whose aggregate average daily volume is ``adv`` (currency) and typical daily
    volatility ``sigma_daily``: cost per unit traded ``= k sigma sqrt(Q/ADV)`` with ``Q = A T / days`` traded a day, so ``kappa = k sigma sqrt(T / (days ADV))``. A HYPOTHESIS about the market, not an estimate."""
    if min(sigma_daily, adv, turnover_per_year, impact_coefficient) <= 0:
        raise ValueError("all inputs must be positive")
    return float(impact_coefficient * sigma_daily * np.sqrt(turnover_per_year / (trading_days * adv)))


def capacity_for_book(gross: pd.Series, traded: pd.Series, sigma_daily: float, adv: float, impact_coefficient: float = 1.0, linear_cost: float = 0.0, floor_share: float = 0.5,
                      periods_per_year: float = 252.0) -> dict:
    """Closed-form capacity of a book from its own series. ``traded`` is the TRADED notional per period (``signal_book(...)["turnover"]``: purchases plus sales, ``sum|dw|``), which is the quantity the impact
    model charges (the explicit per-trade square-root-law cost ``capacity.impact_cost`` of the same trades equals ``T kappa sqrt(A)``, checked in the tests): feeding the ONE-WAY half instead would
    understate the cost by ``2 sqrt(2)`` and overstate capacity. Returns the inputs (``gross_alpha_per_year``, ``traded_per_year``, ``kappa``) and :func:`capacity_closed_form`'s result."""
    both = pd.concat([gross.rename("g"), traded.rename("t")], axis=1).dropna()
    g_ann, T = float(both["g"].mean() * periods_per_year), float(both["t"].mean() * periods_per_year)
    out = {"gross_alpha_per_year": g_ann, "traded_per_year": T, "linear_cost": float(linear_cost)}
    if T <= 0:
        raise ValueError("the book never trades: no turnover to charge")
    kappa = kappa_from_market(sigma_daily, adv, T, impact_coefficient)
    out["kappa"] = kappa
    if g_ann <= 0:
        return {**out, "closed_form": None, "note": "the gross alpha is not positive: no capacity to compute"}
    return {**out, "closed_form": capacity_closed_form(g_ann, T, linear_cost, kappa, floor_share)}
