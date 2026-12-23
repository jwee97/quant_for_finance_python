"""Verifier's regression checks for the two literals and the layer move made by the integration pass: (a) src/cashflow/liquidation_model.py is a verbatim move of the old src/algo/liquidation.py code (the old source
of commit 070d534 is embedded below and executed as the reference), the old import path still resolves to the same objects; (b) the architecture ratchet only went down; (c) the number of portfolio-engine analyses
went from 30 to 31 because exactly one analysis ('rates') was added."""

from __future__ import annotations

import ast
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from tests.test_pfe_api import app  # noqa: F401

ROOT = pathlib.Path(__file__).resolve().parents[1]
OLD_SOURCE = r'''
"""Liquidation costs: how long a portfolio takes to sell and what that costs.

A position worth ``X`` dollars in a stock that trades ``ADV`` dollars a day cannot be sold at once: at a share ``p`` of the day's volume it takes ``X / (p ADV)`` days, during which the price can move
against you (the timing risk) and your own selling moves it (impact). :func:`liquidation_profile` prices that for every position with the same cost model as the execution algorithms
(:mod:`src.algo.impact`: half the spread, power-law temporary impact ``eta sigma (q/V)^beta`` on each day's slice, and the permanent impact ``gamma sigma X / (2 ADV)``) for a CONSTANT-RATE liquidation,
and :func:`liquidation_horizon` says how long it takes to turn a given share of the whole portfolio into cash. The same arithmetic caps positions in the ``liquidity_cap`` allocator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def liquidation_profile(values, adv, sigma, spread=0.0004, participation: float = 0.10, eta: float = 0.142, beta: float = 0.6, gamma: float = 0.30) -> pd.DataFrame:
    """The liquidation of each position at ``participation`` of the day's dollar volume, one slice per day.

    ``values`` are signed dollar positions by ticker, ``adv`` the average daily dollar volume, ``sigma`` the daily return volatility (0.012 = 1.2%), ``spread`` the quoted spread as a fraction of price
    (a scalar or by ticker). Returns one row per ticker with ``value``, ``days`` to liquidate, the cost in basis points of the position's value split into ``spread_bps``, ``temporary_bps`` and
    ``permanent_bps`` (``cost_bps`` their sum), the cost in ``dollars``, and ``risk_bps``: the standard deviation of the shortfall that price moves add over the days it takes, in basis points of the value."""
    if not 0 < participation <= 1:
        raise ValueError("0 < participation <= 1")
    values = pd.Series(values, dtype=float)
    adv, sigma = pd.Series(adv, dtype=float).reindex(values.index), pd.Series(sigma, dtype=float).reindex(values.index)
    spread = pd.Series(spread, index=values.index, dtype=float) if np.isscalar(spread) else pd.Series(spread, dtype=float).reindex(values.index)
    rows = {}
    for ticker, value in values.items():
        x, v, s, half = abs(float(value)), float(adv[ticker]), float(sigma[ticker]), 0.5 * float(spread[ticker])
        if x <= 0 or not np.isfinite(v) or v <= 0 or not np.isfinite(s):
            rows[ticker] = {"value": float(value), "days": 0.0 if x <= 0 else np.inf, "spread_bps": 0.0, "temporary_bps": 0.0, "permanent_bps": 0.0, "cost_bps": 0.0 if x <= 0 else np.inf,
                            "dollars": 0.0 if x <= 0 else np.inf, "risk_bps": 0.0 if x <= 0 else np.inf}
            continue
        per_day = participation * v
        full, rest = int(x // per_day), x - int(x // per_day) * per_day
        slices = np.array([per_day] * full + ([rest] if rest > 1e-9 * x else []))
        temporary = float((slices * eta * s * (slices / v) ** beta).sum() / x)                               # the volume left to others is the whole day's ADV: q / V with V = adv
        permanent = 0.5 * gamma * s * x / v
        remaining = x - np.cumsum(slices)                                                                  # still held at the end of each day
        risk = s * float(np.sqrt((remaining ** 2).sum()) / x) if len(slices) > 1 else 0.0
        rows[ticker] = {"value": float(value), "days": x / per_day, "spread_bps": 1e4 * half, "temporary_bps": 1e4 * temporary, "permanent_bps": 1e4 * permanent,
                        "cost_bps": 1e4 * (half + temporary + permanent), "dollars": x * (half + temporary + permanent), "risk_bps": 1e4 * risk}
    return pd.DataFrame(rows).T[["value", "days", "spread_bps", "temporary_bps", "permanent_bps", "cost_bps", "dollars", "risk_bps"]]


def liquidation_horizon(values, adv, participation: float = 0.10, shares=(0.5, 0.9, 0.99)) -> dict:
    """Days to turn each share of the portfolio's gross value into cash when every position is sold in parallel at ``participation`` of its own dollar volume.

    A position that cannot be sold at all (no volume data) never counts as liquidated, so a share the portfolio cannot reach comes back as ``inf``."""
    values = pd.Series(values, dtype=float)
    adv = pd.Series(adv, dtype=float).reindex(values.index)
    gross = float(values.abs().sum())
    if gross <= 0:
        return {s: 0.0 for s in shares}
    rate = (participation * adv).where(adv > 0, 0.0).fillna(0.0).to_numpy()
    size = values.abs().to_numpy()
    out = {}
    for share in shares:
        lo, hi = 0.0, float(np.max(np.where(rate > 0, size / np.maximum(rate, 1e-300), 0.0)))
        if np.minimum(size, rate * hi).sum() < share * gross * (1.0 - 1e-9):
            out[share] = float("inf")
            continue
        for _ in range(60):                                                                                  # the liquidated value is increasing in the days: bisect
            mid = 0.5 * (lo + hi)
            if np.minimum(size, rate * mid).sum() >= share * gross:
                hi = mid
            else:
                lo = mid
        out[share] = float(hi)
    return out
'''


def _funcs(src: str) -> dict:
    tree = ast.parse(src)
    out = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            n.body = [b for b in n.body if not (isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant) and isinstance(b.value.value, str))]      # docstrings are not code
            out[n.name] = ast.dump(n)
    return out


def test_the_moved_liquidation_code_is_identical_to_the_code_it_replaced():
    new = _funcs((ROOT / "src/cashflow/liquidation_model.py").read_text())
    old = _funcs(OLD_SOURCE)
    assert set(old) == {"liquidation_profile", "liquidation_horizon"} and set(new) >= set(old)
    for name in old:
        assert new[name] == old[name], name
    shim = (ROOT / "src/algo/liquidation.py").read_text()
    assert "def " not in shim and "from ..cashflow.liquidation_model import" in shim


def test_the_old_import_path_is_the_same_object_and_numerically_identical_to_the_old_implementation():
    from src.algo import liquidation as old_path
    from src.cashflow import liquidation_model as new_path

    assert old_path.liquidation_profile is new_path.liquidation_profile and old_path.liquidation_horizon is new_path.liquidation_horizon
    ns: dict = {}
    exec(compile(OLD_SOURCE, "old_liquidation.py", "exec"), ns)
    rng = np.random.default_rng(0)
    for _ in range(20):
        names = [f"T{i}" for i in range(6)]
        v = pd.Series(rng.normal(0, 5e6, 6), index=names)
        adv = pd.Series(np.exp(rng.normal(np.log(2e7), 0.7, 6)), index=names)
        sig = pd.Series(rng.uniform(0.005, 0.03, 6), index=names)
        part = float(rng.uniform(0.02, 0.5))
        pd.testing.assert_frame_equal(ns["liquidation_profile"](v, adv, sig, participation=part), new_path.liquidation_profile(v, adv, sig, participation=part), rtol=0, atol=0)
        assert ns["liquidation_horizon"](v, adv, part) == new_path.liquidation_horizon(v, adv, part)
    with pytest.raises(ValueError):
        new_path.liquidation_profile(v, adv, sig, participation=0.0)


def test_the_cashflow_layer_no_longer_imports_the_algorithm_layer_and_the_ratchet_only_went_down():
    import subprocess

    tree = ast.parse((ROOT / "src/cashflow/redemption.py").read_text())
    mods = [(n.module or "", n.level) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any("algo" in m for m, _ in mods)
    new = json.loads((ROOT / "config/architecture_baseline.json").read_text())
    try:
        old = json.loads(subprocess.check_output(["git", "show", "070d534:config/architecture_baseline.json"], cwd=ROOT, stderr=subprocess.DEVNULL))
    except Exception:                                                                                         # noqa: BLE001 - history not available (e.g. a shallow copy)
        pytest.skip("commit 070d534 is not available in this checkout")
    # Every difference from the 070d534 baseline is named: the cashflow edge was removed (the point of this test) and ONE edge was added later and recorded on purpose (62d327e, the benchmark-policy
    # registry read lazily by the neural-SDE demo, a deferred import). A further addition, or a second removal, fails here until it is named too.
    assert set(old["upward_imports"]) - set(new["upward_imports"]) == {"src/cashflow/redemption.py -> src.algo.liquidation [module-level]"}
    assert set(new["upward_imports"]) - set(old["upward_imports"]) == {"src/mathlib/demo_nsde.py -> src.benchmarks [deferred]"}
    assert len(new["upward_imports"]) == len(old["upward_imports"])
    assert new["module_level_cycle_packages"] == old["module_level_cycle_packages"]


def test_the_portfolio_engine_has_31_analyses_because_exactly_rates_was_added(app):
    cat = app.extra_get["/api/pfengine/catalog"]({})
    ids = [(t, k["id"]) for t, ks in cat["tabs"].items() for k in ks]
    assert len(ids) == 31 and ("validate", "rates") in ids
    without = [i for i in ids if i != ("validate", "rates")]
    assert len(without) == 30
