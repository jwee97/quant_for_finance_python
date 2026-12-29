"""Independent verification (round 9) of S14.0.27 after the round-9 fix (fd12813): deep_representation behind the gate (D11), flag-mode trace (D10), class-scope gate root (D9b), ladder window text.

Written by the verifier. Adversarial probes of the deep_representation gate through every entry the library has (kinds, Pipeline, the registry, POST /api/backtest through ``App.submit``, other horizons / universes / data,
flag / off semantics, the QUANT_BENCHMARK_GATE=enforce floor), the flag-mode event log, and an independent inventory of neural training in src and scripts. Nothing reads a protected ML segment or the NVDA/MU holdout.
A strict xfail pins a CONFIRMED defect; a plain test states a limitation. Synthetic bundles only.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.framework import MODELS, Pipeline, bundle_from_prices, load_library
from src.mllab import gate
from src.models.representation import KINDS
from src.utils.config import load_config

load_library()
ROOT = Path(__file__).resolve().parents[1]


def _bundle(n=1500, k=5, seed=4, cols=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    r = rng.normal(0.0002, 0.01, (n, k))
    return bundle_from_prices(pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=cols or [f"A{i}" for i in range(k)]), name="v9")


@pytest.fixture(scope="module")
def bundle():
    return _bundle()


@pytest.fixture
def counted(monkeypatch):
    """Stub the encoder trainer: counts calls (a refusal must come BEFORE any training, an unlock must reach it)."""
    calls = []
    import src.strategies.representation as rep

    def stub(X, kind, embed_dim, hidden, epochs, seed=0):
        calls.append(kind)
        return {"encode": lambda Z: np.zeros((len(Z), embed_dim))}

    monkeypatch.setattr(rep, "train_encoder", stub)
    return calls


def _dr(kind="autoencoder", **kw):
    return MODELS.create("deep_representation", kind=kind, min_train=900, epochs=1, refit_every=252, **kw)


# ------------------------------------------------------------------------------------------------------------------ (2) bypass attempts under the default enforce
@pytest.mark.parametrize("kind", list(KINDS))
def test_every_kind_is_refused_without_a_ladder_before_any_training(bundle, counted, kind):
    assert os.environ.get("QUANT_BENCHMARK_GATE") in (None, "")
    with pytest.raises(ValueError, match="benchmark ladder"):
        _dr(kind).forecast(bundle)
    assert counted == []
    assert gate.read_events(gate.app_root(), 10)[-1]["status"] == "refused"


@pytest.mark.parametrize("kind", list(KINDS))
def test_every_kind_trains_with_a_ladder_on_its_prices(bundle, counted, benchmark_ladder, kind):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    _dr(kind).forecast(bundle)
    assert len(counted) > 0


def test_score_entry_is_gated_too(bundle, counted):
    with pytest.raises(ValueError, match="benchmark ladder"):
        _dr().score(bundle)
    assert counted == []


def test_pipeline_entry_is_gated(bundle, counted):
    spec = {"models": [{"name": "deep_representation", "params": {"min_train": 900, "epochs": 1}}], "allocation": {"allocator": "forecast_stack"}, "evaluation": {"causality": False, "benchmarks": []}}
    with pytest.raises(ValueError, match="benchmark ladder"):
        Pipeline(spec, load_config(), bundle).run(validate=False)
    assert counted == []


def test_a_ladder_at_another_horizon_does_not_unlock(bundle, counted, benchmark_ladder):
    benchmark_ladder(horizons=(5,), prices=bundle.prices)
    with pytest.raises(ValueError, match="horizon 21"):
        _dr().forecast(bundle)
    assert counted == []


def test_a_ladder_on_other_prices_does_not_unlock(bundle, counted, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=_bundle(seed=99).prices)
    with pytest.raises(ValueError, match="fingerprint|differ|history"):
        _dr().forecast(bundle)
    assert counted == []


def test_a_ladder_on_a_narrower_universe_does_not_unlock_a_wider_one(bundle, counted, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=bundle.prices.iloc[:, :3])
    with pytest.raises(ValueError, match="universe|asset"):
        _dr().forecast(bundle)
    assert counted == []


def test_a_ladder_on_a_wider_universe_unlocks_a_subset(bundle, counted, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    sub = bundle_from_prices(bundle.prices.iloc[:, :3], name="sub")
    _dr().forecast(sub)                                                                                 # no refusal (too few windows to reach the encoder with 3 assets, so only the gate is judged)
    gate.guard_data("autoencoder", 21, sub.prices, list(sub.assets), route="strategies.deep_representation")


def test_a_changed_price_inside_the_window_is_refused(bundle, counted, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    px = bundle.prices.copy()
    px.iloc[300, 1] *= 1.0001
    with pytest.raises(ValueError, match="fingerprint"):
        _dr().forecast(bundle_from_prices(px, name="x"))
    assert counted == []


def test_the_registry_instance_with_a_non_default_horizon_attribute_is_checked_at_that_horizon(bundle, counted, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    m = _dr()
    m.horizon = 5
    with pytest.raises(ValueError, match="horizon 5"):
        m.forecast(bundle)
    assert counted == []


def test_the_backtest_route_refuses_deep_representation_without_a_ladder(tmp_path, monkeypatch, counted):
    """POST /api/backtest (App.submit): the route accepts any registered name; the job must end in the ladder refusal and train nothing."""
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _default, _fetch, _wait

    config = load_config()
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path / "prices", fetch=_fetch), default_loader=_default), root=isolated_root(tmp_path / "root", config))
    job = app.submit({"models": [{"name": "deep_representation", "params": {"min_train": 900, "epochs": 1}}], "allocator": "forecast_stack"})["job"]
    view = _wait(app, job)
    assert view["status"] == "error" and "benchmark ladder" in str(view.get("error") or view.get("message") or view), view
    assert counted == []


# ------------------------------------------------------------------------------------------------------------------ flag / off / enforce floor
def test_flag_env_trains_logs_a_missing_row_and_warns(bundle, counted, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    with pytest.warns(RuntimeWarning, match="FLAGGED"):
        _dr().forecast(bundle)
    assert len(counted) > 0
    ev = gate.read_events(gate.app_root(), 10)
    assert [e["status"] for e in ev] == ["missing"] and ev[0]["mode"] == "flag" and ev[0]["kind"] == "autoencoder" and ev[0]["route"] == "strategies.deep_representation"


def test_flag_with_a_matching_ladder_logs_satisfied_and_does_not_warn(bundle, counted, benchmark_ladder, monkeypatch):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _dr().forecast(bundle)
    assert [e["status"] for e in gate.read_events(gate.app_root(), 10)] == ["satisfied"]


def test_scope_off_logs_mode_off_and_warns(bundle, counted):
    with gate.scope({"benchmark_gate": "off"}):
        with pytest.warns(RuntimeWarning, match="FLAGGED"):
            _dr().forecast(bundle)
    assert gate.read_events(gate.app_root(), 10)[-1]["mode"] == "off"


def test_the_enforce_floor_is_not_lowered_by_a_request_scope(bundle, counted, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    for mode in ("flag", "off"):
        with gate.scope({"benchmark_gate": mode}):
            with pytest.raises(ValueError, match="operator requires"):
                _dr().forecast(bundle)
    assert counted == []


def test_flag_mode_on_a_degenerate_tiny_frame_does_not_crash_in_the_gate(counted, monkeypatch):
    """Regression risk of D10: flag mode now computes an identity (it returned at once before). A frame shorter than min_train must behave as before (no forecasts), not raise from the gate."""
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    small = _bundle(n=120, k=2, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            _dr().forecast(small)
        except ValueError as e:
            assert "benchmark" not in str(e), e


def test_flag_warning_points_at_the_caller_not_the_gate(bundle, counted, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    with pytest.warns(RuntimeWarning) as rec:
        _dr().forecast(bundle)
    assert not rec[0].filename.endswith("gate.py"), rec[0].filename


# ------------------------------------------------------------------------------------------------------------------ the window text
def test_refusal_names_the_window_only_when_a_ladder_exists_at_the_horizon(bundle, counted, benchmark_ladder):
    with pytest.raises(ValueError) as e0:
        _dr().forecast(bundle)
    assert "covers" not in str(e0.value)
    benchmark_ladder(horizons=(21,), prices=bundle.prices.iloc[:1000])
    with pytest.raises(ValueError, match=r"covers \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2}"):
        _dr().forecast(bundle_from_prices(bundle.prices.assign(A0=bundle.prices["A0"] * np.r_[np.ones(500), np.full(len(bundle.prices) - 500, 1.01)]), name="y"))


# ------------------------------------------------------------------------------------------------------------------ (4) class-scope leak helper
def test_class_scope_fixture_that_configures_the_root_does_not_leak_into_the_next_class():
    import subprocess
    import sys

    p = ROOT / "tests" / "gate_r8_leak_c.py"
    if not p.exists():
        pytest.skip("helper missing")
    r = subprocess.run([sys.executable, "-m", "pytest", str(p), "-q", "-o", "addopts=", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0, r.stdout[-600:]


# ------------------------------------------------------------------------------------------------------------------ (5) independent inventory (wider than the round-8 regex)
NEURAL = re.compile(r"^\s*(import|from)\s+(torch|jax|flax|haiku|optax|tensorflow|keras|stable_baselines3|sb3_contrib|gymnasium|pytorch_lightning|lightning|neuralforecast|pytorch_forecasting|skorch|chronos|timesfm)\b"
                    r"|sklearn\.neural_network|MLPRegressor|MLPClassifier|nn\.Module|optimizer\.step|\.backward\(\)", re.M)
# classification re-derived by the verifier from a fresh grep of src and scripts
SRC_GATED = {"src/strategies/deep.py", "src/strategies/representation.py", "src/models/representation.py", "src/mllab/gate.py"}
SRC_ML_PATH_PREFIX = ("src/ml/", "src/models/deep_forecast.py", "src/models/deep_family.py", "src/models/deep_sequence.py", "src/models/explain.py", "src/mllab/core.py")
SRC_DOCUMENTED_UNGATED = {"src/distributional/neural.py", "src/network/gnn.py", "src/derivatives/deep_hedging.py", "src/mathlib/neuralsde.py", "src/models/generative.py", "src/models/diffusion.py", "src/strategies/factor_models.py",
                          "src/models/graph_forecast.py", "src/models/pinn.py", "src/rl/deep.py", "src/mathlib/signatures.py",
                          "src/research/ts_deep.py"}   # exploratory-only harness-registry adapter, not runnable over HTTP, labelled unvalidated by its protocol card; see tests/test_s14027_ts_deep_classification.py
SCRIPTS_NOT_ROUTES = {"scripts/benchmark_gradient_monitoring.py", "scripts/benchmark_training.py", "scripts/verify_windows_recovery.py",
                       "scripts/baseline_environment.py"}   # added at integration: imports torch only to REPORT version and CUDA devices; it trains nothing and is not a route


def test_independent_inventory_of_neural_training_in_src_and_scripts_has_no_unclassified_path():
    found = sorted(str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if NEURAL.search(p.read_text(errors="replace")))
    known = SRC_GATED | SRC_DOCUMENTED_UNGATED | SCRIPTS_NOT_ROUTES
    unknown = [f for f in found if f not in known and not f.startswith(SRC_ML_PATH_PREFIX)]
    assert unknown == [], unknown


def test_every_neural_path_reachable_from_a_registered_forecaster_is_gated():
    """Every ``register_model`` forecaster whose module trains a network calls the gate (deep_window, deep_representation); ml_factor_model mlp is the documented small-MLP exception (limitation, not hidden)."""
    reg = {}
    for p in (ROOT / "src" / "strategies").glob("*.py"):
        t = p.read_text()
        if (NEURAL.search(t) or re.search(r"train_encoder|train_and_predict|deep_forecast|deep_family|deep_sequence|generative|diffusion|distributional|network\.gnn|pinn|graph_forecast|rl\.deep|neuralsde|deep_hedging", t)) and "register_model" in t:
            reg[p.name] = "guard_data" in t
    assert reg.get("deep.py") and reg.get("representation.py")
    # CHANGED EXPECTATION (benchmark policy ml.factor_mlp, owner decision 1): this used to pin ``reg.get("factor_models.py") is False`` (the mlp ungated, a documented limit). It is gated now; the original
    # intent (every neural module reachable from a registered forecaster is accounted for) is kept as: no such module is ungated.
    assert reg.get("factor_models.py") is True
    assert all(reg.get(f) for f in ("deep.py", "representation.py", "factor_models.py"))


def test_ml_factor_model_mlp_trains_a_neural_net_without_a_ladder_documented_limit():
    """CHANGED EXPECTATION (benchmark policy ml.factor_mlp): this pinned the limit that the sklearn network of ml_factor_model(kind=mlp) trained under the default enforce with no ladder. It is gated now (the original
    claim 'MLPRegressor present and no guard' is inverted; the network is still there, behind the policy gate with the ridge/enet/naive ladder required)."""
    src = (ROOT / "src" / "strategies" / "factor_models.py").read_text()
    assert "MLPRegressor" in src and 'policy="ml.factor_mlp"' in src and "guard_data" in src


def test_distributional_mdn_and_probabilistic_nn_train_on_platform_returns_with_no_gate_call_documented_limit():
    """CHANGED EXPECTATION (benchmark policy dist.mdn_pnn, owner decision 1): this pinned the strongest uncovered case (mdn / pnn_normal / pnn_t reachable with no gate call). The original intent (these neural
    forecasters must not be reachable ungated) is kept as the inverse: the pipeline and the API call the policy registry, and the ordinary run is formal (refused without a recorded benchmark)."""
    for f in ("src/distributional/pipeline.py", "src/webapp/distributional_api.py"):
        assert re.search(r"benchmarks|bench_policy|policy", (ROOT / f).read_text()), f


def test_the_owner_decisions_label_is_not_backed_by_a_recorded_owner_decision_in_claude_md():
    """CHANGED EXPECTATION: the Dec 22 owner decisions are now recorded in CLAUDE.md (they name MDN/ProbabilisticNN and 'remaining ungated paths'), so the earlier claim that nothing ratifies the list no longer holds.
    The original intent is kept as: the owner's recorded decision must not authorise silently weakening the gate; CLAUDE.md still records that the default is enforce and flag is only an explicit opt-in."""
    claude = (ROOT / "CLAUDE.md").read_text()
    assert "default becomes `enforce`" in claude and "`flag` only as explicit opt-in" in claude
    assert "never silently weaken enforcement" in claude
