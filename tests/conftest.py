"""Shared fixtures.

Tests run on small synthetic panels by default so the suite is fast and does
not depend on the network or on the downloaded dataset. The few tests that
need the real data skip cleanly when it is absent.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

# The dashboards default to observed-only data. Most tests exercise the platform's simulated chains, curves and coins on purpose, so the session runs with model data allowed (the app reads this when
# it is built, and module-scoped app fixtures are built before any function fixture); a test of the observed-only behaviour sends ``data_mode=observed`` itself.
os.environ["QUANT_OBSERVED_ONLY"] = "0"

# The app compares the code on disk with the code it loaded and shows a "restart needed" banner when they differ. A browser test run takes many minutes; saving a source file in that time (or switching branches) used to
# raise the banner under whichever test was open, and fail it for a reason that has nothing to do with the test. The suite freezes the signature at the value taken when the process started; the tests of the check
# itself (tests/test_webapp.py) change LAUNCH_SIGNATURE or call code_signature(root) directly, so they still see a difference.
from src.webapp import api as _api  # noqa: E402

_api.FROZEN_SIGNATURE = _api.LAUNCH_SIGNATURE


@pytest.fixture(autouse=True)
def _no_finzdata_key(monkeypatch):
    """A developer's own Finzdata key must never make a test call the real service: a test that needs a key sets one itself and gives the client a fake transport."""
    monkeypatch.delenv("FINZDATA_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _short_deep_hedge(monkeypatch):
    """The hedging report trains a network (about half a minute at the app's budget). Tests that only read the report get a few steps; the tests of the network itself set their own budget."""
    from src.assets import option_models

    for key, value in (("iterations", 12), ("min_iterations", 4), ("batch", 256)):
        monkeypatch.setitem(option_models.DEEP_HEDGE, key, value)


_GATE_FALLBACK = {}


@pytest.fixture(autouse=True, scope="session")
def _gate_fallback_root(tmp_path_factory):
    """The benchmark gate's records (ladders, gate events) live under the app root. A library caller, or a job thread that outlives its test, with no configured root would read and WRITE the repository's own ``mllab/``
    folder: for the whole session the gate gets a private root that nothing records a ladder in, until an app configures its own."""
    from src.mllab import gate

    mp = pytest.MonkeyPatch()
    if gate.ROOT is None:
        _GATE_FALLBACK["root"] = tmp_path_factory.mktemp("gate_fallback")
        mp.setattr(gate, "ROOT", _GATE_FALLBACK["root"])
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _gate_root_is_private_per_test(tmp_path_factory, monkeypatch):
    """A test that configured no app root gets its own empty gate root, so a ladder one test records is never seen by the next. This does not relax the gate (the default policy is ``enforce``): a test that trains a
    neural network records a real ladder with the ``benchmark_ladder`` fixture. A test whose app configured a root keeps it."""
    from src.mllab import gate

    if gate.ROOT is None or gate.ROOT == _GATE_FALLBACK.get("root"):
        monkeypatch.setattr(gate, "ROOT", tmp_path_factory.mktemp("gate_root"))


@pytest.fixture(autouse=True, scope="module")
def _gate_root_restored_after_module():
    """A module-scoped app fixture calls ``gate.configure(root)``; without this the next module would read that module's root WITH ITS LADDERS. The root is put back when the module ends."""
    from src.mllab import gate

    saved = gate.ROOT
    yield
    gate.ROOT = saved


@pytest.fixture(autouse=True, scope="class")
def _gate_root_restored_after_class():
    """A class-scoped fixture that calls ``gate.configure(root)`` (root and ladders) does not leak into the next class of the module (D9b)."""
    from src.mllab import gate

    saved = gate.ROOT
    yield
    gate.ROOT = saved


@pytest.fixture(autouse=True)
def _gate_root_restored_after_test():
    """A function-scoped fixture or test that calls ``gate.configure`` does not leak its root into the next test."""
    from src.mllab import gate

    saved = gate.ROOT
    yield
    gate.ROOT = saved


@pytest.fixture
def benchmark_ladder():
    """``benchmark_ladder(horizons=(5, 21), prices=None, root=None)``: RECORD a real benchmark ladder (the naive, ridge and lasso baselines walk-forward fitted and tested on ``prices``, ``mllab.ablate.benchmark_ladder``) under
    ``root`` (default: the gate's own app root), which is what the benchmark gate asks for before a neural network trains. It is not a stub and does not switch the gate off."""
    from tests.gate_helpers import record_real_ladder

    from src.mllab import gate

    def record(horizons=(5, 21), prices=None, root=None, **kw):
        return record_real_ladder(root if root is not None else gate.app_root(), horizons, prices, **kw)

    return record


@pytest.fixture
def recorded_benchmark_ladder(benchmark_ladder, monkeypatch):
    """For a test module that trains neural networks through the LIBRARY (``make_model``, ``run_experiment``, subprocess scenarios): record a real ladder at the horizons the modules use (``mark with pytestmark = pytest.mark.usefixtures(
    "recorded_benchmark_ladder")``) in the gate's app root, and point ``QUANT_APP_ROOT`` at it so a child process finds the same record. A real ladder (see ``benchmark_ladder``), the gate stays on."""
    from src.mllab import gate

    records = benchmark_ladder(horizons=(1, 5, 10, 21, 42, 63))
    monkeypatch.setenv("QUANT_APP_ROOT", str(gate.app_root()))
    return records


@pytest.fixture(scope="module")
def module_benchmark_ladder(tmp_path_factory):
    """The module-scoped counterpart of ``recorded_benchmark_ladder``: a real ladder (naive, ridge, lasso on random-walk prices) recorded once in a private root that ``QUANT_APP_ROOT`` points at, so module-scoped fixtures and the
    child processes they start (the recovery and checkpoint scenarios) find it. The gate stays on."""
    from tests.gate_helpers import record_real_ladder

    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("ladder_root")
    record_real_ladder(root, (1, 5, 10, 21, 42, 63))
    mp.setenv("QUANT_APP_ROOT", str(root))
    yield root
    mp.undo()


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(20240101)


@pytest.fixture(scope="session")
def dates():
    return pd.bdate_range("2015-01-01", periods=1200)


@pytest.fixture(scope="session")
def tickers():
    return ["AAA", "BBB", "CCC", "DDD", "EEE"]


@pytest.fixture(scope="session")
def synthetic_returns(dates, tickers, rng):
    """Correlated returns with deliberately different volatilities."""
    n, k = len(dates), len(tickers)
    common = rng.normal(0.0, 0.008, size=(n, 1))
    idiosyncratic = rng.normal(0.0, 0.006, size=(n, k))
    scale = np.array([0.4, 0.8, 1.0, 1.6, 2.5])
    values = (common * scale + idiosyncratic * scale) + 0.0003
    return pd.DataFrame(values, index=dates, columns=tickers)


@pytest.fixture(scope="session")
def synthetic_prices(synthetic_returns):
    return 100.0 * (1.0 + synthetic_returns).cumprod()


@pytest.fixture(scope="session")
def synthetic_market(synthetic_prices, synthetic_returns, tickers):
    from src.data.loader import MarketData

    prices = synthetic_prices
    investable = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    # One asset lists late, so investability is exercised rather than assumed.
    investable.iloc[:200, investable.columns.get_loc("EEE")] = False
    prices = prices.where(investable)
    return MarketData(
        prices=prices,
        close=prices,
        adjustment_ratio=pd.DataFrame(1.0, index=prices.index, columns=prices.columns),
        volume=pd.DataFrame(1e6, index=prices.index, columns=prices.columns),
        high=prices * 1.005,
        low=prices * 0.995,
        open_=prices,
        filled_mask=pd.DataFrame(False, index=prices.index, columns=prices.columns),
        investable=investable,
        data_version="test",
        asset_class={t: "equity" for t in tickers},
        group={t: "grp" for t in tickers},
    )


@pytest.fixture(scope="session")
def real_market():
    """The real cleaned panel, or a skip when it has not been built."""
    from src.data.loader import MarketData
    from src.utils.config import load_config

    config = load_config()
    if not (config.path("processed") / "prices_adjusted.csv").exists():
        pytest.skip("processed data not built; run `python -m experiments.stage01_data`")
    return MarketData.from_processed(config.path("processed"), config.path("metadata"),
                                     config.asset_class_map, config.group_map)


@pytest.fixture
def boosters_without_openmp(tmp_path, monkeypatch):
    """LightGBM and XGBoost as they behave on a machine without the OpenMP runtime: importing either raises (``OSError: libgomp.so.1: cannot open shared object file`` from LightGBM, XGBoost's own
    error type from XGBoost). The fakes sit first on the import path for the length of the test, in front of the real packages if those are installed."""
    (tmp_path / "lightgbm.py").write_text("raise OSError('libgomp.so.1: cannot open shared object file: No such file or directory')\n")
    (tmp_path / "xgboost.py").write_text(
        "class XGBoostError(ValueError):\n    pass\n\n\n"
        "raise XGBoostError('XGBoost Library (libxgboost.so) could not be loaded.\\nLikely causes:\\n  * OpenMP runtime is not installed\\n  (libgomp.so for Linux and other UNIX-like OSes)')\n")
    for name in ("lightgbm", "xgboost"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
