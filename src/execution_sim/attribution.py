"""Execution quality attribution (S19.0.24): implementation shortfall that sums EXACTLY to the total, benchmark slippage, and the spread decomposition of single trades; plus slippage models (S19.0.07).

Implementation shortfall (Perold 1988). A parent order to trade ``Q`` shares (``s = +1`` buy, ``-1`` sell) is decided when the price is ``P_d`` (the *decision price*), reaches the market when the mid
is ``P_a`` (the *arrival price*), is executed in fills ``(q_i, p_i)`` whose mids just before each fill were ``m_i``, and the evaluation ends at the price ``P_e``. The paper portfolio holds all ``Q`` shares
from ``P_d``; the real one holds the ``Q_f = sum q_i`` shares that were filled, paid ``sum q_i p_i`` and ``F`` in fees. In currency, a positive number is a COST::

    IS = s Q (P_e - P_d)  -  [ s (Q_f P_e - sum q_i p_i) - F ]                        paper P&L less actual P&L
       =   s Q_f (P_a - P_d)                      delay           (decision to arrival, on the shares that were filled)
         + s sum q_i (m_i - P_a)                  market move     (arrival to each fill: price drift AND the order's own impact; not separable without a counterfactual)
         + s sum q_i (p_i - m_i)                  execution       (spread and slippage: the fill price against the mid at the fill)
         + s (Q - Q_f)(P_e - P_d)                 opportunity     (what the unfilled shares would have earned)
         + F                                      fees

The identity is algebraic: the five terms add to ``IS`` to rounding, whatever the fills are (tested with random fills, buys and sells, partial fills and no fills). When a counterfactual mid path (the price
without the order, known only in a simulation) is supplied the market-move term is split into ``market drift`` (``s sum q_i (m0_i - P_a)``) and ``own impact`` (``s sum q_i (m_i - m0_i)``), again exactly.

``benchmark_slippage`` measures the same fills against other benchmarks (arrival, decision, interval VWAP, close) in basis points of the benchmark; ``spread_decomposition`` splits one trade's effective
half-spread into a realised spread and a price impact (Hasbrouck-style, exact: ``effective = realised + impact``).

Reference: Perold (1988) The implementation shortfall: paper versus reality, Journal of Portfolio Management 14(3):4-9 (as cited; not re-read for this module).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ParentOrder:
    side: int                 # +1 buy, -1 sell
    quantity: float           # the intended quantity Q (positive)
    decision_price: float     # P_d
    arrival_price: float      # P_a
    end_price: float          # P_e
    fees: float = 0.0

    def __post_init__(self):
        if self.side not in (1, -1) or not self.quantity > 0 or not all(np.isfinite(v) and v > 0 for v in (self.decision_price, self.arrival_price, self.end_price)) or self.fees < 0:
            raise ValueError("side is +1/-1; quantity and the three prices are finite and positive; fees non-negative")


def implementation_shortfall(order: ParentOrder, sizes: Sequence[float], prices: Sequence[float], mids: Sequence[float], counterfactual_mids: Sequence[float] | None = None) -> dict:
    """The shortfall of a parent order and its exact decomposition (see the module docstring). ``sizes``, ``prices`` and ``mids`` are the fills' quantities, prices and the mid just before each fill."""
    q, p, m = (np.asarray(v, dtype=float) for v in (sizes, prices, mids))
    if not (len(q) == len(p) == len(m)) or (len(q) and (np.any(q <= 0) or not np.all(np.isfinite(p)) or not np.all(np.isfinite(m)))):
        raise ValueError("sizes, prices and mids must be equal-length, finite, with positive sizes")
    Qf = float(q.sum())
    if Qf > order.quantity * (1 + 1e-12):
        raise ValueError(f"fills ({Qf:g}) exceed the intended quantity ({order.quantity:g})")
    s = order.side
    paper = s * order.quantity * (order.end_price - order.decision_price)
    actual = s * (Qf * order.end_price - float((q * p).sum())) - order.fees
    total = paper - actual
    delay = s * Qf * (order.arrival_price - order.decision_price)
    move = s * float((q * (m - order.arrival_price)).sum())
    execution = s * float((q * (p - m)).sum())
    opportunity = s * (order.quantity - Qf) * (order.end_price - order.decision_price)
    parts = {"delay": delay, "market_move": move, "execution": execution, "opportunity": opportunity, "fees": float(order.fees)}
    out = {"total": float(total), "parts": parts, "sum_of_parts": float(sum(parts.values())), "gap": float(total - sum(parts.values())), "paper_pnl": float(paper), "actual_pnl": float(actual),
           "filled": Qf, "fill_rate": Qf / order.quantity, "notional_at_decision": float(order.quantity * order.decision_price),
           "bps_of_decision_notional": {k: float(1e4 * v / (order.quantity * order.decision_price)) for k, v in {**parts, "total": total}.items()}}
    if counterfactual_mids is not None:
        m0 = np.asarray(counterfactual_mids, dtype=float)
        if len(m0) != len(q):
            raise ValueError("one counterfactual mid per fill")
        drift = s * float((q * (m0 - order.arrival_price)).sum())
        own = s * float((q * (m - m0)).sum())
        out["market_move_split"] = {"market_drift": drift, "own_impact": own, "gap": float(move - drift - own)}
    return out


def benchmark_slippage(side: int, sizes: Sequence[float], prices: Sequence[float], benchmark: float) -> dict:
    """Average fill price against ``benchmark``: positive = worse than the benchmark. In price units and basis points of the benchmark; the sign convention is the same for buys and sells."""
    q, p = np.asarray(sizes, dtype=float), np.asarray(prices, dtype=float)
    if side not in (1, -1) or not benchmark > 0 or len(q) != len(p) or len(q) == 0 or np.any(q <= 0):
        raise ValueError("side +1/-1, a positive benchmark and at least one fill with positive size")
    avg = float((q * p).sum() / q.sum())
    d = side * (avg - benchmark)
    return {"average_fill_price": avg, "slippage": d, "bps": float(1e4 * d / benchmark)}


def interval_vwap(trade_prices: Sequence[float], trade_sizes: Sequence[float]) -> float:
    q, p = np.asarray(trade_sizes, dtype=float), np.asarray(trade_prices, dtype=float)
    if len(q) == 0 or np.any(q <= 0):
        raise ValueError("at least one trade, positive sizes")
    return float((q * p).sum() / q.sum())


def spread_decomposition(side, price, mid_before, mid_after) -> dict:
    """Per trade (arrays or scalars; ``side`` +1 when the AGGRESSOR bought): effective half-spread ``s (p - m_t)``, realised half-spread ``s (p - m_{t+d})`` and price impact ``s (m_{t+d} - m_t)``, with
    ``effective = realised + impact`` exactly. A positive realised spread is what the liquidity provider kept; a positive price impact is the part of the effective cost that the market moved."""
    s, p, m0, m1 = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (side, price, mid_before, mid_after))
    eff = s * (p - m0)
    real = s * (p - m1)
    imp = s * (m1 - m0)
    return {"effective": eff, "realised": real, "impact": imp, "gap": float(np.abs(eff - real - imp).max()) if len(eff) else 0.0}


# ----------------------------------------------------------------------------------------------------------------------------------- slippage models
def fixed_slippage_price(mid: float, bps: float, side: int) -> float:
    """The assumed model: the fill is ``bps`` basis points of the mid worse than the mid (an ASSUMPTION unless calibrated to the platform's own fills)."""
    if side not in (1, -1) or not mid > 0 or not (np.isfinite(bps) and bps >= 0):
        raise ValueError("side +1/-1, mid > 0, bps >= 0")
    return float(mid * (1.0 + side * bps / 1e4))


def delay_slippage(drift_per_time: float, sigma_per_sqrt_time: float, delay: float, side: int) -> dict:
    """Slippage from DELAY: an order that reaches the market ``delay`` after the decision trades at the price then. For a price with drift ``a`` and volatility ``sigma`` (per unit of time) the expected
    shortfall of a buy is ``a delay`` (a sell: ``-a delay``) and its standard deviation ``sigma sqrt(delay)``. The expectation is not zero only if the signal that triggered the order predicts the price
    (alpha decay): for an uninformed order with a martingale price the expected delay cost is 0 and only the variance remains."""
    if side not in (1, -1) or not (delay >= 0 and sigma_per_sqrt_time >= 0):
        raise ValueError("side +1/-1, delay >= 0, sigma >= 0")
    return {"expected": float(side * drift_per_time * delay), "std": float(sigma_per_sqrt_time * np.sqrt(delay))}
