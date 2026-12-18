"""Instruments of every asset class as exposures the allocator can hold (MASTER_SPEC section 18: equities, FX, futures, options, crypto, rates and swaps where data and models exist).

The allocator works in **weights = currency exposure / capital**. A position of ``q`` units of an instrument with contract multiplier ``m`` at price ``S`` and delta ``d`` has the exposure ``q m S d`` (a spot,
future, perpetual or FX position has ``d = 1``; an option's delta-equivalent exposure uses its Black-Scholes(-Merton) or Black-76 delta from :meth:`src.instruments.options.Option.greeks`), and its return per
unit of weight is the underlying's return. For such **linear exposures the P&L identity is exact**: ``q m (S_1 - S_0) = (q m S_0 d) * ((S_1 - S_0) / S_0)`` for ``d = 1`` (checked in the tests to rounding);
for an option it is first order, and the second-order error ``(1/2) Gamma (dS)^2`` is **not** in the covariance risk: :func:`option_second_order_error` returns it and the exposure record lists
``unmodelled`` risks (gamma, vega, theta) instead of hiding them.

**Margin.**  Futures, perpetuals and short options post margin rather than the full notional. ``margin_rate`` per instrument (initial margin as a fraction of the exposure, from ``initial_margin`` when
``margin_type`` is ``percent``; per-contract fixed margins are converted at the current price) feeds ``sum_i m_i |w_i| <= margin budget`` of :class:`.core.EngineConstraints`, so a book can be 300% gross in
notional and still within a 30% margin budget; the cash left after margin earns the cash rate in the user's accounting, which this module does not model.

**Lots.**  :func:`contracts_for_weights` converts weights to contracts with :meth:`Instrument.round_quantity` (toward zero, whole lots) and returns the resulting rounding error in weight units: small
for liquid ETFs, large for a futures contract worth a quarter of a small account.

**Rates and swaps.**  A swap's or bond's exposure is its PV01 (value change for one basis point): the position's P&L is ``-PV01 * d(yield)`` to first order, so the 'return' series the covariance is
estimated on must be the change in the rate (or the rate-factor), with exposure ``PV01 / capital`` per basis point. :func:`dv01_exposure` builds that mapping from a supplied PV01 (the swap pricer
:func:`src.swaps.risk.pv01` computes it from a curve set; no historical swap-curve data is bundled with the platform, so a covariance of swap risk factors must be supplied by the user).

**What is not modelled** (``SUPPORT``): options' gamma/vega/theta in the risk; inverse (coin-margined) contracts, whose P&L is non-linear in the price; physical delivery and expiry/roll logic (a continuous
series is assumed); cross-currency conversion beyond a supplied FX series (``src/ml/alloc_fx.py`` handles currency conversion for the ML allocation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...instruments.base import Instrument

SUPPORT = {
    "equity": {"status": "supported", "exposure": "price x quantity", "data_on_platform": "bundled daily ETF/stock prices and volumes (15 ETFs)", "unmodelled": []},
    "fx": {"status": "supported", "exposure": "base-currency notional of the pair", "data_on_platform": "no bundled FX series (the FX allocation module converts supplied series)", "unmodelled": ["carry/swap points unless in the return series"]},
    "future": {"status": "supported", "exposure": "multiplier x price x contracts; margin budget", "data_on_platform": "no bundled futures series", "unmodelled": ["roll yield unless the series is roll-adjusted", "expiry"]},
    "crypto": {"status": "supported (linear contracts)", "exposure": "price x quantity; margin budget", "data_on_platform": "BTC and ETH perpetual daily series with funding", "unmodelled": ["inverse contracts (non-linear)", "funding unless in the returns"]},
    "option": {"status": "partial: delta-equivalent exposure only", "exposure": "delta x multiplier x underlying price", "data_on_platform": "simulated chains only", "unmodelled": ["gamma", "vega", "theta", "early exercise"]},
    "bond": {"status": "partial: PV01 exposure", "exposure": "PV01 per unit; rate-change covariance supplied", "data_on_platform": "bond ETFs (price series), no yield curves", "unmodelled": ["convexity", "credit spread risk unless in the series"]},
    "swap": {"status": "partial: PV01 exposure", "exposure": "PV01 from the swap pricer; rate-factor covariance supplied", "data_on_platform": "none (synthetic curves only)", "unmodelled": ["convexity", "basis", "collateral discounting changes"]},
}


def exposure_per_unit(inst: Instrument, price: float, *, delta: float = 1.0) -> float:
    """Signed currency exposure of one unit: ``multiplier * price * delta`` (sign of the position handled by the quantity)."""
    if price <= 0 or not np.isfinite(price):
        raise ValueError("the price must be positive")
    if getattr(inst, "inverse", False):                                              # perpetuals, dated futures and options alike: any contract settled in the coin it is written on
        raise ValueError("an inverse (coin-margined) contract has a non-linear P&L in the price and is not mapped to a linear exposure")
    return float(inst.contract_multiplier * price * delta)


def margin_rate(inst: Instrument, price: float) -> float:
    """Initial margin as a fraction of the exposure of one unit: ``initial_margin`` itself for ``percent`` margins, ``initial_margin / (multiplier * price)`` for ``fixed`` per-contract margins, 1 for
    full-payment instruments (the whole notional is paid), 0 for ``none``."""
    if inst.margin_type == "percent":
        return float(inst.initial_margin)
    if inst.margin_type == "fixed":
        return float(inst.initial_margin / (inst.contract_multiplier * price))
    if inst.margin_type == "none":
        return 1.0 if inst.cash_style in ("full_payment", "premium", "currency_exchange") else 0.0
    raise ValueError(f"margin type '{inst.margin_type}' has no linear rate here (portfolio margin is a scenario scan)")


def exposure_in_base(inst: Instrument, price: float, fx, at, policy, *, delta: float = 1.0) -> dict:
    """The exposure of one unit in the BOOK'S base currency (``research.units``): ``exposure_per_unit`` is in the instrument's own currency; it is converted once with the exchange rate public at ``at`` under the
    stated stale policy. An instrument already in the base currency is not converted (recorded no-op). Raises ``FxUnavailable`` when no usable rate exists: a currency is never assumed to be the base."""
    from ...research.units import Money

    local = exposure_per_unit(inst, price, delta=delta)
    cv = fx.to_base(Money(local, inst.currency), at, policy)
    return {"exposure_local": local, "currency": inst.currency, "exposure_base": cv.amount_out, "base": fx.base, "rate": cv.rate, "rate_observed_at": None if cv.observed_at is None else str(cv.observed_at), "stale": cv.stale, "noop": cv.noop}


def exposure_table(instruments: dict, prices: dict, deltas: dict | None = None, *, fx=None, at=None, policy=None) -> pd.DataFrame:
    """One row per instrument: asset class, exposure per unit, margin rate and the list of risks the covariance does not carry. With ``fx`` (a ``research.units.FxRateBook``), ``at`` and ``policy`` two
    columns are added: ``exposure_base`` (the exposure per unit converted to the base currency with the rate public at ``at``) and ``fx_stale``."""
    deltas = deltas or {}
    rows = {}
    for key, inst in instruments.items():
        d = float(deltas.get(key, 1.0))
        rows[key] = {"asset_class": inst.asset_class, "type": inst.instrument_type, "exposure_per_unit": exposure_per_unit(inst, float(prices[key]), delta=d), "margin_rate": margin_rate(inst, float(prices[key])),
                     "delta": d, "unmodelled": ", ".join(SUPPORT.get(inst.asset_class, {}).get("unmodelled", []))}
        if fx is not None:
            e = exposure_in_base(inst, float(prices[key]), fx, at, policy, delta=d)
            rows[key].update(exposure_base=e["exposure_base"], fx_stale=e["stale"])
    return pd.DataFrame(rows).T


def contracts_for_weights(weights: pd.Series, capital: float, instruments: dict, prices: dict, deltas: dict | None = None) -> pd.DataFrame:
    """Contracts for each target weight (rounded toward zero to whole lots) and the weight actually obtained: ``weight_error = held - target`` shows what lot rounding does."""
    if capital <= 0:
        raise ValueError("capital must be positive")
    deltas = deltas or {}
    out = {}
    for key, w in weights.items():
        inst = instruments[key]
        per = exposure_per_unit(inst, float(prices[key]), delta=float(deltas.get(key, 1.0)))
        q = inst.round_quantity(w * capital / per)
        held = q * per / capital
        out[key] = {"target_weight": float(w), "contracts": float(q), "held_weight": float(held), "weight_error": float(held - w), "exposure_per_unit": per}
    return pd.DataFrame(out).T


def dv01_exposure(pv01_per_unit: float, quantity: float, capital: float) -> float:
    """Exposure of a rates position in 'return per basis point of rate change' per unit of capital: ``-pv01 * quantity / capital`` (a positive PV01 gains when rates fall)."""
    if capital <= 0:
        raise ValueError("capital must be positive")
    return float(-pv01_per_unit * quantity / capital)


def option_second_order_error(gamma: float, d_underlying: float, quantity: float = 1.0, multiplier: float = 1.0) -> float:
    """``(1/2) Gamma (dS)^2 * quantity * multiplier``: what the delta-equivalent exposure misses for a move ``dS`` of the underlying."""
    return float(0.5 * gamma * d_underlying ** 2 * quantity * multiplier)


def support_matrix() -> list[dict]:
    return [{"asset_class": k, **v} for k, v in SUPPORT.items()]
