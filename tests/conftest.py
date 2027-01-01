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

# scipy loads its Matrix Market extension (an OpenMP library) lazily, on the first scipy.io.mmwrite / mmread. A test that triggered it changed the process-wide thread counts and the isolation guard reported an error at
# teardown, for whichever test came first (nine errors in tests/test_verify_phase2_gatestage_r9_records.py after another test had used it). Loading it here, once, before any test, makes the count constant.
try:
    import scipy.io  # noqa: E402,F401
    import scipy.io._fast_matrix_market  # noqa: E402,F401
    import scipy.sparse  # noqa: E402,F401
except Exception:  # pragma: no cover - scipy is a hard dependency; a broken extension must not stop collection
    pass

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
def _lab_ledger_policy_local_dev(monkeypatch):
    """The PRODUCTION default for privileged Alpha Lab / ML Lab actions (ledger commit and settlement, promotion, experiment deletion, trial-count reset) is an authenticated operator key (src/webapp/labauth.py,
    policy 'operator', fail closed). The older suite exercises those actions on the page token alone, so it runs under the documented 'local_dev' policy; tests/test_verify_phase2_labauth.py set the policy themselves."""
    monkeypatch.setenv("QUANT_LAB_LEDGER_POLICY", "local_dev")


@pytest.fixture(autouse=True)
def _short_deep_hedge(monkeypatch):
    """The hedging report trains a network (about half a minute at the app's budget). Tests that only read the report get a few steps; the tests of the network itself set their own budget."""
    from src.assets import option_models

    for key, value in (("iterations", 12), ("min_iterations", 4), ("batch", 256)):
        monkeypatch.setitem(option_models.DEEP_HEDGE, key, value)



# ------------------------------------------------------------------------------------------------------------------------------------------------ test-isolation guard
# A test that leaves process-wide state changed makes the NEXT test's outcome depend on the order the tests ran in (the root cause class behind several recorded "passes alone, fails in the suite" failures). The guard
# takes a snapshot before the fixtures of a test are set up and compares it AFTER every fixture (monkeypatch included) has been torn down, so only a change nobody undid is reported. It reports the change as an error
# of the test that made it, then RESTORES the state, so one leak is one error and not a cascade. Mode: environment variable QUANT_ISOLATION_GUARD = "fail" (default) | "warn" | "off".
#
# The first and the last test of a module (class) are compared for the working directory only: the module-scoped fixtures built or torn down there change env and the gate root on purpose.
# What is compared: os.environ (every key and value), the working directory, ``src.mllab.gate.ROOT``, and the thread counts of the BLAS / OpenMP libraries (only when no ``blas_serial`` holder is inside: a background
# job that is still running legitimately holds the limit at one thread). Allowlist (documented in docs/engineering_test_stability.md): the env keys below, which pytest or an imported library changes by itself.
_ENV_ALLOW_KEYS = {"PYTEST_CURRENT_TEST", "PYGAME_HIDE_SUPPORT_PROMPT", "KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK"}                # pytest rewrites the first on every phase; pygame and the OpenMP runtimes set the others when first imported (lazy, idempotent import side effects)
_ENV_ALLOW_PREFIXES = ("COV_CORE_", "COVERAGE_", "TORCHINDUCTOR_", "TRITON_")                                                            # coverage plugins, if installed


def _guard_state() -> dict:
    state = {"env": {k: v for k, v in os.environ.items() if k not in _ENV_ALLOW_KEYS and not k.startswith(_ENV_ALLOW_PREFIXES)}, "cwd": os.getcwd(), "gate_root": None, "blas": None}
    gate = sys.modules.get("src.mllab.gate")
    if gate is not None:
        state["gate_root"] = getattr(gate, "ROOT", None)
    threads = sys.modules.get("src.utils.threads")
    if threads is not None and getattr(threads._SerialBlas, "_count", 0) == 0 and "threadpoolctl" in sys.modules:
        try:
            from threadpoolctl import threadpool_info

            state["blas"] = {(i.get("filepath") or i.get("prefix"), i.get("internal_api")): i.get("num_threads") for i in threadpool_info()}
        except Exception:                                                                                      # noqa: BLE001 - a guard must never fail a test because it could not look
            state["blas"] = None
    return state


def _guard_diff(before: dict, after: dict) -> list[str]:
    out = []
    for k in sorted(set(before["env"]) | set(after["env"])):
        if before["env"].get(k) != after["env"].get(k):
            out.append(f"os.environ[{k!r}]: {before['env'].get(k)!r} -> {after['env'].get(k)!r}")
    if before["cwd"] != after["cwd"]:
        out.append(f"working directory: {before['cwd']} -> {after['cwd']}")
    if before["gate_root"] is not None and before["gate_root"] != after["gate_root"]:                       # None: the session fixture below has not given the gate its fallback root yet (first test)
        out.append(f"src.mllab.gate.ROOT: {before['gate_root']} -> {after['gate_root']}")
    if before["blas"] is not None and after["blas"] is not None:
        both = set(before["blas"]) & set(after["blas"])                                                   # a library that was first imported by this test (torch's OpenMP) is not a change of a setting
        changed = {k: (before["blas"][k], after["blas"][k]) for k in both if before["blas"][k] != after["blas"][k]}
        if changed:
            out.append(f"BLAS/OpenMP thread counts (before, after): {changed}")
    return out


def _guard_restore(before: dict) -> None:
    for k in [k for k in os.environ if k not in before["env"] and k not in _ENV_ALLOW_KEYS and not k.startswith(_ENV_ALLOW_PREFIXES)]:
        del os.environ[k]
    for k, v in before["env"].items():
        if os.environ.get(k) != v:
            os.environ[k] = v
    if os.getcwd() != before["cwd"]:
        os.chdir(before["cwd"])
    gate = sys.modules.get("src.mllab.gate")
    if gate is not None and getattr(gate, "ROOT", None) != before["gate_root"]:
        gate.ROOT = before["gate_root"]
    if before["blas"] is not None:
        try:
            from threadpoolctl import ThreadpoolController

            for lib in ThreadpoolController().lib_controllers:
                want = before["blas"].get((lib.filepath, lib.internal_api))
                if want is not None and lib.num_threads != want:
                    lib.set_num_threads(want)
        except Exception:                                                                                      # noqa: BLE001 - restoring is best effort; the error above already names the leak
            pass


_GUARD_BEFORE: dict = {}


def _wider_finalizers(item) -> int:
    """How many finalizers the module, class and session nodes of ``item`` hold: it grows when this test's setup builds a wider-scoped fixture for the first time (a module fixture requested lazily by a middle test)."""
    stack = getattr(item.session._setupstate, "stack", {})
    return sum(len(stack[node][0]) for node in item.listchain()[:-1] if node in stack)


def _in_warm_scope(item) -> bool:
    """True when the module and class of ``item`` are already set up, i.e. no module- or class-scoped fixture is built in this test's setup (those fixtures legitimately change env and the gate root for the whole module)."""
    stack = getattr(item.session._setupstate, "stack", {})
    return all(node in stack for node in item.listchain()[:-1])


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    if os.environ.get("QUANT_ISOLATION_GUARD", "fail") != "off":
        _GUARD_BEFORE[item.nodeid] = [_guard_state(), _in_warm_scope(item), _wider_finalizers(item)]


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    entry = _GUARD_BEFORE.get(item.nodeid)
    if entry is not None and _wider_finalizers(item) != entry[2]:
        entry[1] = False                                                                                         # this test's setup built a module / class / session fixture: it changes state on purpose


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_teardown(item, nextitem):
    result = yield                                                                                              # every fixture of the test (function scope, and the wider ones that end here) has been torn down
    entry = _GUARD_BEFORE.pop(item.nodeid, None)
    if entry is None:
        return result
    before, warm, _ = entry
    after = _guard_state()
    cold_end = nextitem is None or nextitem.listchain()[:-1] != item.listchain()[:-1]                           # this teardown also ends the module's (class's) or the session's fixtures
    if not warm or cold_end:                                                                                    # their setup / teardown changes state on purpose: only the working directory is compared then
        changes = [] if before["cwd"] == after["cwd"] else [f"working directory: {before['cwd']} -> {after['cwd']}"]
    else:
        changes = _guard_diff(before, after)
    if changes:
        _guard_restore(before)
        message = "this test left process-wide state changed (the next test would depend on it): " + "; ".join(changes)
        if os.environ.get("QUANT_ISOLATION_GUARD", "fail") == "warn":
            import warnings

            warnings.warn(message, stacklevel=1)
        else:
            raise AssertionError(message)
    return result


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


@pytest.fixture(autouse=True)
def _gate_global_state_isolation():
    """The licence gate keeps a process-wide shadow log and an activation cache; clear them around every test so a decision recorded by one test cannot appear in another (the order-dependent browser failures of gate stage round 4/5)."""
    import sys
    gate = sys.modules.get("src.dataplatform.gate")
    if gate is not None:
        gate.LOG.clear()
        gate._ACTIVATION_CACHE.clear()
    yield
    gate = sys.modules.get("src.dataplatform.gate")
    if gate is not None:
        gate.LOG.clear()
        gate._ACTIVATION_CACHE.clear()


def _retire_gatestage6(items) -> None:
    """Gate stage round 6: skip the OLD test cases listed in tests/retired_gatestage6.txt (premise legitimately changed: the storage backup route is an export route and returns no bytes, the lab prefixes are gone, the resolver is
    consulted once per request, the six scan idioms are detected). The old assertions are untouched; the replacements are in tests/test_verify_phase2_gatestage6.py."""
    path = os.path.join(os.path.dirname(__file__), "retired_gatestage6.txt")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        retired = {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    skip = pytest.mark.skip(reason="RETIRED gate stage round 6: premise changed; replacement in tests/test_verify_phase2_gatestage6.py")
    for item in items:
        if item.nodeid in retired:
            item.add_marker(skip)


def _retire_temporal4(items) -> None:
    """Temporal round 4: skip the OLD test cases listed in tests/retired_temporal4.txt (premise legitimately changed by the fail-closed judge(), sealed verdicts, store-derived vintage, exact cache hits and the moved base commit; each was
    judged individually). The old assertions are untouched; the replacements are in tests/test_verify_phase2_temporal4_replacements.py."""
    path = os.path.join(os.path.dirname(__file__), "retired_temporal4.txt")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        retired = {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    skip = pytest.mark.skip(reason="RETIRED temporal round 4: premise changed; replacement in tests/test_verify_phase2_temporal4_replacements.py")
    for item in items:
        if item.nodeid in retired:
            item.add_marker(skip)


def _retire_temporal5(items) -> None:
    """Temporal round 5/6: skip the OLD cases in tests/retired_temporal5.txt (premise superseded: a policy-gated node with no tier now gets the explicit exploratory status, never 'run_unclaimed'). Old assertions untouched;
    replacements in tests/test_phase2_temporal_v5_fixes.py."""
    path = os.path.join(os.path.dirname(__file__), "retired_temporal5.txt")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        retired = {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    skip = pytest.mark.skip(reason="RETIRED temporal round 5: gated node with no tier is exploratory now; replacement in tests/test_phase2_temporal_v5_fixes.py")
    for item in items:
        if item.nodeid in retired:
            item.add_marker(skip)


def _retire_wave3e(items) -> None:
    """Wave 3e: skip the OLD cases listed in tests/retired_wave3e.txt (premises superseded: prewhitened HAC default, build_report legitimately used by two producers, a fixed-seed single draw of a 10% type-I event, an unseeded 2^-11
    chance flake). Old assertions untouched; replacements in tests/test_inference_wave3f_replacements.py."""
    path = os.path.join(os.path.dirname(__file__), "retired_wave3e.txt")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        retired = {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    skip = pytest.mark.skip(reason="RETIRED Wave 3e: premise superseded; replacement in tests/test_inference_wave3f_replacements.py")
    for item in items:
        if item.nodeid in retired:
            item.add_marker(skip)


def _retire_wave3g(items) -> None:
    """Wave 3g: skip the OLD cases listed in tests/retired_wave3g.txt (premises superseded by the bootstrap-t MCS, the committed-series i.i.d. stamp and the bias-corrected prewhitened HAC). Old assertions untouched; replacements in tests/test_inference_wave3g.py."""
    path = os.path.join(os.path.dirname(__file__), "retired_wave3g.txt")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        retired = {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    skip = pytest.mark.skip(reason="RETIRED Wave 3g: premise superseded; replacement in tests/test_inference_wave3g.py")
    for item in items:
        if item.nodeid in retired:
            item.add_marker(skip)


def _retire_wave3h(items) -> None:
    """Wave 3h: skip the OLD cases listed in tests/retired_wave3h.txt (premises superseded by the effective-df HAC reference, the scale-aware constant test and the externally-supplied-selection label). Old assertions untouched; replacements in tests/test_inference_wave3h.py."""
    path = os.path.join(os.path.dirname(__file__), "retired_wave3h.txt")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        retired = {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    skip = pytest.mark.skip(reason="RETIRED Wave 3h: premise superseded; replacement in tests/test_inference_wave3h.py")
    for item in items:
        if item.nodeid in retired:
            item.add_marker(skip)


def pytest_collection_modifyitems(config, items):
    """Skip the OLD tests listed in tests/retired_round17.txt (premise legitimately changed by the strict scalar-time gate; the unchanged bodies run under the explicit legacy policy in tests/test_section5_round16_legacy_policy.py)."""
    _retire_gatestage6(items)
    _retire_temporal4(items)
    _retire_temporal5(items)
    _retire_wave3e(items)
    _retire_wave3g(items)
    _retire_wave3h(items)
    path = os.path.join(os.path.dirname(__file__), "retired_round17.txt")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        retired = {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    skip = pytest.mark.skip(reason="RETIRED round 17: premise changed by the strict scalar-time gate; replacement in tests/test_section5_round16_legacy_policy.py")
    for item in items:
        if item.nodeid in retired:
            item.add_marker(skip)
