"""Liquidation cost and horizon of a position (spread, power-law temporary impact, permanent impact at a constant participation rate).

The implementation lives in :mod:`src.cashflow.liquidation_model` (a lower layer: the cash-flow package prices redemption liquidation with it and may not import from the execution-algorithm layer above it); this module keeps the
original import path working, so ``from src.algo.liquidation import liquidation_profile`` is unchanged."""

from __future__ import annotations

from ..cashflow.liquidation_model import liquidation_horizon, liquidation_profile

__all__ = ["liquidation_horizon", "liquidation_profile"]
