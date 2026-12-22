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


def default_bundle_prices(rows: int = 900) -> pd.DataFrame:
    """The last ``rows`` days of the platform's own bundled prices (the ``etf`` universe a CLI or library run reads by default): a ladder recorded on them is run on data those runs look at (same assets, identical history over the window)."""
    from src.framework import load_default_bundle
    from src.utils.config import load_config

    return load_default_bundle(load_config()).prices.astype(float).iloc[-int(rows):]


def record_real_ladder(root, horizons=(5, 21), prices: pd.DataFrame | None = None, models=LADDER_MODELS, seed: int = 0) -> list:
    """Run the benchmark ladder for each horizon on ``prices`` and append the platform ladder record under ``root``, with the identity of ``prices`` (universe, window, fingerprints). Returns the records. A test that trains
    a network passes the prices (the bundle's) the network will train on: a ladder recorded on other data does not unlock it."""
    px = prices if prices is not None else default_prices()
    records = []
    for h in horizons:
        panel = cm.platform_panel(px, int(h))
        key = (panel_key(px), int(h), tuple(models), int(seed))
        if key not in _LADDER_CACHE:                                                                      # the same real computation on the same data gives the same answer: run it once per distinct (prices, horizon)
            first_test = max(int(0.4 * len(panel.dates)), 120)
            r = ab.benchmark_ladder(panel, tuple(models), first_test, 42, 0.05, None, seed)
            _LADDER_CACHE[key] = (r["best"], [m for m in models if bool(r["table"].loc[m, "earns_complexity"])])
        best, earned = _LADDER_CACHE[key]
        identity = bench_gate.ladder_dataset(px, int(h), cm.panel_fingerprint(panel))                  # the data identity: this universe, these dates, this price history, this label
        records.append(bench_gate.record_ladder(root, int(h), models, best, earned, f"test-ladder-h{h}", dataset=identity))
    return records


_LADDER_CACHE: dict = {}


def panel_key(px: pd.DataFrame) -> str:
    """A content key of a price frame (values, dates, columns)."""
    import hashlib

    h = hashlib.sha256(np.ascontiguousarray(px.to_numpy(dtype=np.float64)).tobytes())
    h.update(str((list(px.columns), str(px.index[0]), str(px.index[-1]), px.shape)).encode())
    return h.hexdigest()
