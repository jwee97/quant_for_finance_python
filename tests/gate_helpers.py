"""The benchmark gate in tests (S14.0.27, default policy ``enforce``).

A test that trains a neural network does not switch the gate off: it records a REAL benchmark ladder first. ``record_real_ladder`` does what the ML Lab's ladder route does (``mllab.ablate.benchmark_ladder``
on a platform panel built from prices by ``mllab.core.platform_panel``, then ``mllab.gate.record_ladder``): the naive and ridge baselines (and, by default, one more rung) are actually walk-forward fitted and
tested on the given prices. Nothing is stubbed; the record is exactly the one the gate looks for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.mllab import ablate as ab
from src.mllab import core as cm
from src.mllab import gate as bench_gate

LADDER_MODELS = ("naive", "ridge", "lasso")


def default_prices(n_assets: int = 8, n_days: int = 520, seed: int = 11) -> pd.DataFrame:
    """Random-walk prices long enough for the platform panel (252 days of feature history plus a first test block)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-05", periods=n_days)
    r = 0.0003 + 0.006 * rng.standard_normal((n_days, 1)) + 0.010 * rng.standard_normal((n_days, n_assets))
    return pd.DataFrame(100.0 * np.cumprod(1.0 + r, axis=0), index=idx, columns=[f"A{i:02d}" for i in range(n_assets)])


def record_real_ladder(root, horizons=(5, 21), prices: pd.DataFrame | None = None, models=LADDER_MODELS, seed: int = 0) -> list:
    """Run the benchmark ladder for each horizon on ``prices`` and append the platform ladder record under ``root``. Returns the records."""
    px = prices if prices is not None else default_prices()
    records = []
    for h in horizons:
        panel = cm.platform_panel(px, int(h))
        first_test = max(int(0.4 * len(panel.dates)), 120)
        r = ab.benchmark_ladder(panel, tuple(models), first_test, 42, 0.05, None, seed)
        earned = [m for m in models if bool(r["table"].loc[m, "earns_complexity"])]
        records.append(bench_gate.record_ladder(root, int(h), models, r["best"], earned, f"test-ladder-h{h}"))
    return records
