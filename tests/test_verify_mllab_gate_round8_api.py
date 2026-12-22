"""Independent verification (round 8) of S14.0.27 after the round-8 fix (1ae39d0): D8 (truncated last ladder line), D9 (gate.ROOT leaking between test modules) and the backtest ``deep_window`` forecaster behind the gate.

Written by the verifier, not by the implementer. Adversarial: damaged ladder files of every kind and concurrent appenders, gate.ROOT after exceptions / module / class fixtures, every ``deep_window`` kind, horizon spelling and
call path, the unset-date limit, flag/off semantics and the event log, and an INVENTORY of every place in ``src`` that builds a neural network (drift guard: a new trainer must be classified here).
A strict xfail pins a CONFIRMED defect (it fails when the defect is fixed, so the pin is then removed); a plain test states a limitation or a judgement and does not hide it. Nothing here reads a protected ML
segment or the NVDA/MU holdout; the bundles are synthetic.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.framework import MODELS, Pipeline, bundle_from_prices, load_library
from src.mllab import gate
from src.strategies import deep as deep_mod
from src.utils.config import load_config
from tests.gate_helpers import default_prices, record_real_ladder

load_library()
ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def _bundle(n=1500, k=5, seed=4):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    r = rng.normal(0.0002, 0.01, (n, k))
    return bundle_from_prices(pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=[f"A{i}" for i in range(k)]), name="v8")


@pytest.fixture(scope="module")
def bundle():
    return _bundle()


def _dw(kind="nbeats", **kw):
    return MODELS.create("deep_window", kind=kind, min_train=900, max_epochs=1, **{k: v for k, v in kw.items()})


@pytest.fixture
def no_training(monkeypatch):
    """Replace the network trainer by a stub that counts calls and returns zeros: a refusal must happen BEFORE any training, an unlock must reach it."""
    calls = []

    def stub(kind, Xt, at, yt, Xv, av, yv, Xs, as_, seed, n_assets, net_kwargs, settings):
        calls.append(kind)
        return {"pred": np.zeros(len(Xs))}

    monkeypatch.setattr(deep_mod, "train_and_predict", stub)
    return calls


def _fake_dataset(horizon=5):
    return {"version": 1, "universe": ["X"], "start": "2020-01-01", "end": "2020-12-31", "target": f"excess_ret_{horizon}", "target_family": "forward_return", "horizon": horizon, "features": "x", "panel_hash": "h", "asset_hashes": {"X": "0" * 16}}


def _append(root, i, horizon=5):
    return gate.record_ladder(root, horizon, ["naive", "ridge"], "ridge", [], f"r{i}", dataset=_fake_dataset(horizon))


# ------------------------------------------------------------------------------------------------------------------ (2) D8: a damaged tail never swallows the next ladder
TAILS = {
    "truncated json fragment": b'{"at": "2020-01-01", "source": "platform", "hori',
    "binary garbage, no newline": b"\x00\xff\xfe\x80garbage",
    "truncated utf-8 multibyte": b'{"a": "\xe2\x82',
    "lone carriage return": b"\r",
    "whitespace only": b"   ",
    "huge fragment (1 MB)": b'{"x": "' + b"a" * 1_000_000,
    "valid record without trailing newline": json.dumps({"source": "platform", "horizon": 5, "models": ["naive", "ridge"], "dataset": _fake_dataset()}).encode(),
}


@pytest.mark.parametrize("name", list(TAILS))
def test_the_ladder_recorded_after_any_damaged_tail_is_read_and_a_prior_valid_record_survives(tmp_path, name):
    p = tmp_path / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True)
    p.write_bytes(TAILS[name])
    _append(tmp_path, 1, horizon=21)
    recs = gate.read_records(tmp_path)
    assert recs[-1]["horizon"] == 21 and recs[-1]["request_hash"] == "r1", name
    assert gate.find(tmp_path, 21) is not None
    if name.startswith("valid record"):
        assert len(recs) == 2 and gate.find(tmp_path, 5) is not None                                        # the earlier valid line was not lost either
    raw = p.read_bytes()
    assert raw.endswith(b"\n") and raw.count(b"\n") == 2


def test_a_crlf_file_is_not_corrupted_and_a_truncated_crlf_tail_is_repaired(tmp_path):
    p = tmp_path / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True)
    good = json.dumps({"source": "platform", "horizon": 5, "models": ["naive", "ridge"], "dataset": _fake_dataset()})
    p.write_bytes((good + "\r\n" + good + "\r\n").encode() + b'{"at": "20')
    _append(tmp_path, 2, horizon=21)
    recs = gate.read_records(tmp_path)
    assert [r["horizon"] for r in recs] == [5, 5, 21]


def test_a_clean_file_gets_no_blank_line_and_an_empty_or_newline_only_file_is_fine(tmp_path):
    p = tmp_path / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"")
    _append(tmp_path, 1)
    p.write_bytes(b"\n")
    _append(tmp_path, 2)
    assert [r["request_hash"] for r in gate.read_records(tmp_path)] == ["r2"]
    assert b"\n\n\n" not in p.read_bytes()


def test_concurrent_threads_appending_after_a_truncated_tail_lose_no_ladder(tmp_path):
    p = tmp_path / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True)
    p.write_bytes(b'{"fragment": ')
    barrier = threading.Barrier(8)

    def work(t):
        barrier.wait()
        for i in range(25):
            _append(tmp_path, t * 100 + i)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    got = {r["request_hash"] for r in gate.read_records(tmp_path)}
    assert len(got) == 200, f"{200 - len(got)} ladders lost under concurrent appends"


def test_concurrent_processes_appending_after_a_truncated_tail_lose_no_ladder(tmp_path):
    p = tmp_path / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True)
    p.write_bytes(b'{"fragment": ')
    code = ("import sys, json\nfrom src.mllab import gate\nds = json.loads(sys.argv[3])\nroot, w = sys.argv[1], int(sys.argv[2])\n"
            "[gate.record_ladder(root, 5, ['naive', 'ridge'], 'ridge', [], f'r{w * 100 + i}', dataset=ds) for i in range(30)]\n")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), str(w), json.dumps(_fake_dataset())], cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for w in range(5)]
    outs = [(q.wait(timeout=240), q.stderr.read()[-300:]) for q in procs]
    assert all(rc == 0 for rc, _ in outs), outs
    got = {r["request_hash"] for r in gate.read_records(tmp_path)}
    assert len(got) == 150, f"{150 - len(got)} ladders lost under concurrent process appends"


# ------------------------------------------------------------------------------------------------------------------ (2) D9: gate.ROOT is restored
def _run_pytest(*files, expect_rc=None):
    r = subprocess.run([sys.executable, "-m", "pytest", *files, "-q", "-p", "no:cacheprovider", "-o", "addopts=", "-p", "no:randomly"], cwd=ROOT, capture_output=True, text=True, timeout=300, env=ENV)
    return r


def test_gate_root_is_restored_after_exceptions_failing_fixtures_and_module_fixtures():
    r = _run_pytest("tests/gate_r8_leak_a.py", "tests/gate_r8_leak_b.py")
    out = r.stdout
    assert "2 passed" in out or "3 passed" in out, out[-1500:]                                       # helper A: the failing test and the failing fixture are the intended failures
    assert "gate_r8_leak_b.py" not in "".join(l for l in out.splitlines() if l.startswith(("FAILED", "ERROR"))), out[-1500:]
    assert "1 failed" in out and "1 error" in out, out[-800:]                                          # exactly the two deliberate ones: helper B (the observer) failed nothing


@pytest.mark.xfail(strict=True, reason="DEFECT PIN D9b (low, test hygiene, no current user): the conftest restores gate.ROOT per module and per test but not per CLASS. A class-scoped fixture that calls gate.configure(root) leaves "
                   "its root (and ladders) visible to the next class of the same module. Fix: a class-scoped autouse finalizer in tests/conftest.py")
def test_a_class_scoped_app_root_does_not_leak_into_the_next_class_of_the_module():
    r = _run_pytest("tests/gate_r8_leak_c.py")
    assert r.returncode == 0, r.stdout[-600:]


def test_no_test_module_in_the_suite_uses_a_class_or_session_scoped_gate_configure_today():
    """Bounds D9b: the class-scope gap has no user now (grep over tests; the conftest's own session fallback is intended)."""
    hits = []
    for f in (ROOT / "tests").glob("*.py"):
        if f.name in ("conftest.py", "gate_r8_leak_c.py", Path(__file__).name):
            continue
        t = f.read_text(errors="replace")
        if re.search(r'scope\s*=\s*["\'](class|session|package)["\']', t) and ("gate.configure" in t or "_app(" in t):
            hits.append(f.name)
    assert hits == [], hits


# ------------------------------------------------------------------------------------------------------------------ (3) deep_window under the default enforce
def test_every_deep_window_kind_is_refused_before_any_training_without_a_ladder(bundle, no_training):
    for kind in deep_mod.KINDS:
        with pytest.raises(ValueError, match="benchmark ladder"):
            _dw(kind).forecast(bundle)
    assert no_training == []
    refused = [e for e in gate.read_events(gate.app_root()) if e["status"] == "refused" and e["route"] == "strategies.deep_window"]
    assert sorted(e["kind"] for e in refused) == sorted(deep_mod.KINDS)


def test_every_deep_window_kind_is_unlocked_by_a_ladder_on_its_own_prices_and_only_then_reaches_the_trainer(bundle, no_training, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    for kind in deep_mod.KINDS:
        _dw(kind).forecast(bundle)
    assert set(no_training) == set(deep_mod.KINDS)


def test_score_and_the_registry_path_are_gated_too(bundle, no_training):
    with pytest.raises(ValueError, match="benchmark ladder"):
        _dw().score(bundle)
    with pytest.raises(ValueError, match="benchmark ladder"):
        MODELS.create("deep_window", kind="gru", min_train=900, max_epochs=1).forecast(bundle)
    assert no_training == []


def test_kind_spellings_cannot_reach_a_network_without_passing_the_guard(bundle, no_training):
    for bad in ("NBEATS", " nbeats", "nbeats ", "n-beats", "nbeats\x00", "ｎbeats", "nbeats;lstm", None, 3, ["nbeats"], ("nbeats",)):
        with pytest.raises((ValueError, TypeError)):
            _dw(bad)
    assert no_training == []


def test_the_guard_uses_the_models_horizon_a_ladder_at_another_horizon_does_not_unlock(bundle, no_training, benchmark_ladder):
    benchmark_ladder(horizons=(5, 42, 63), prices=bundle.prices)
    with pytest.raises(ValueError, match="horizon 21"):
        _dw().forecast(bundle)
    m = _dw()
    m.horizon = 5
    m.forecast(bundle)                                                                                   # the ladder at ITS horizon unlocks it
    n1 = len(no_training)
    assert n1 > 0
    m2 = _dw()
    m2.horizon = np.int64(42)
    m2.forecast(bundle)
    n2 = len(no_training)
    assert n2 > n1
    m3 = _dw()
    m3.horizon = 21.0
    with pytest.raises((ValueError, TypeError)):
        m3.forecast(bundle)                                                                              # a float horizon is not a bypass: refused (no ladder at 21) or fails downstream
    assert len(no_training) == n2


def test_a_ladder_on_a_wider_panel_unlocks_a_subset_bundle_but_a_bundle_with_an_extra_asset_is_refused(bundle, no_training, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    sub = bundle_from_prices(bundle.prices[["A3", "A1", "A0", "A4"]], name="sub")
    _dw().forecast(sub)
    n = len(no_training)
    assert n > 0
    wide = _bundle(k=6)
    with pytest.raises(ValueError, match="universe|fingerprint"):
        _dw().forecast(wide)
    assert len(no_training) == n


def test_one_price_changed_by_1e_9_inside_the_ladder_window_is_refused(bundle, no_training, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    px = bundle.prices.copy()
    px.iloc[700, 2] *= 1 + 1e-9
    with pytest.raises(ValueError, match="fingerprint.*A2"):
        _dw().forecast(bundle_from_prices(px, name="tweak"))
    assert no_training == []


def test_pipeline_path_is_gated_and_error_names_the_way_forward(bundle, no_training, benchmark_ladder):
    spec = {"models": [{"name": "deep_window", "params": {"kind": "nbeats", "min_train": 900, "max_epochs": 1}}], "allocation": {"allocator": "forecast_stack"}, "evaluation": {"causality": False, "benchmarks": []}}
    with pytest.raises(ValueError, match="Linear versus nonlinear benchmarks"):
        Pipeline(spec, load_config(), bundle).run(validate=False)
    assert no_training == []


def test_the_backtest_validate_option_cannot_pass_under_enforce_for_deep_window_USABILITY_LIMIT(bundle, no_training, benchmark_ladder):
    """STATED, not hidden: ``check_causality`` forecasts on a bundle whose later data is noise: different prices, so the ladder on the real prices does not unlock it and the ML Lab cannot record a ladder on a perturbed
    bundle. ``POST /api/backtest`` with ``validate: true`` and ``deep_window`` therefore always fails closed (the page shows the fingerprint refusal) unless the operator sets QUANT_BENCHMARK_GATE=flag. Not a bypass; an
    availability limit of the fix (the fixer's tests record a second ladder on the perturbed bundle by hand)."""
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    spec = {"models": [{"name": "deep_window", "params": {"kind": "nbeats", "min_train": 900, "max_epochs": 1}}], "allocation": {"allocator": "forecast_stack"}, "evaluation": {"causality": True, "benchmarks": []}}
    with pytest.raises(ValueError, match="fingerprint"):
        Pipeline(spec, load_config(), bundle).run(validate=True)


# ------------------------------------------------------------------------------------------------------------------ (3) flag / off semantics and the event log
def test_flag_via_the_environment_is_the_opt_out_and_off_is_not_an_environment_value(bundle, no_training, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    _dw().forecast(bundle)
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "off")
    with pytest.raises(ValueError, match="must be one of"):
        _dw().forecast(bundle)
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ValueError, match="operator requires"):
        _dw().forecast(bundle)
    assert len(no_training) > 0


def test_an_explicit_enforce_floor_is_not_lowered_by_a_request_scope(bundle, no_training, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with gate.scope({"benchmark_gate": "flag"}):
        with pytest.raises(ValueError):
            _dw().forecast(bundle)
    assert no_training == []


@pytest.mark.xfail(strict=True, reason="DEFECT PIN D10 (low, traceability): deep_window under flag (env or request scope) trains with NO trace. guard_data returns at once when the mode is not enforce: no gate_events row, no FLAGGED warning, "
                   "whereas the ML path writes status flagged/missing into the run and the event log (docs: 'a model trained without a benchmark is visibly marked as such'). Fix: log_event(... status 'missing' / 'flagged') before returning")
def test_a_deep_window_trained_under_flag_leaves_a_record_in_the_event_log(bundle, no_training, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    before = len(gate.read_events(gate.app_root(), 1000))
    _dw().forecast(bundle)
    assert len(gate.read_events(gate.app_root(), 1000)) > before


def test_a_scope_off_without_a_reason_passes_guard_data_the_same_way_it_passes_guard_inherited_limit(bundle, no_training):
    """LIMIT (inherited from ``guard``, not new): the 'off needs a reason' rule lives in ``check`` (API routes); the library choke points read only the mode. Only an API route builds a scope, and the backtest route builds none."""
    with gate.scope({"benchmark_gate": "off"}):
        _dw().forecast(bundle)
    assert len(no_training) > 0


def test_the_backtest_route_never_builds_a_request_scope_so_deep_window_there_is_enforce_or_the_environment():
    src = (ROOT / "src" / "webapp" / "api.py").read_text()
    seg = src[src.index("    def submit(self, body: dict)"):src.index("    def _register(self")]
    assert "benchmark_gate" not in seg and "bench_gate" not in seg


# ------------------------------------------------------------------------------------------------------------------ (5) the unset-date limit, quantified
def test_data_after_the_ladders_window_is_not_compared_the_documented_limit_in_a_concrete_case(no_training, benchmark_ladder):
    """A ladder on rows [0:1200] unlocks a request whose rows [1200:1500] are entirely different data (documented). Quantified on the real bundle in the verification report: 28.2% of its rows (1468 of 5211, 5.9 years)
    follow the ladder's end 2020-11-12, 37% of the days a deep_window with min_train 1260 would forecast."""
    b = _bundle()
    benchmark_ladder(horizons=(21,), prices=b.prices.iloc[:1200])
    px = b.prices.copy()
    px.iloc[1200:] = px.iloc[1200:].to_numpy()[::-1] * 1.7
    _dw().forecast(bundle_from_prices(px, name="later-garbage"))
    assert len(no_training) > 0
    px2 = px.copy()
    px2.iloc[1100, 0] *= 1.01                                                                           # but a change INSIDE the ladder window is refused
    with pytest.raises(ValueError, match="fingerprint"):
        _dw().forecast(bundle_from_prices(px2, name="inside"))


def test_a_returns_frame_that_disagrees_with_the_prices_is_not_checked_a_policy_not_a_security_boundary(bundle, no_training, benchmark_ladder):
    """The fingerprint is of PRICES; the network trains on ``data.returns`` and ``data.investable``. A bundle whose returns were swapped while prices stay identical is unlocked (framework bundles derive returns from prices;
    constructing an inconsistent bundle needs direct code access)."""
    import dataclasses

    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    odd = dataclasses.replace(bundle, returns=bundle.returns.iloc[::-1].set_axis(bundle.returns.index))
    _dw().forecast(odd)
    assert len(no_training) > 0


# ------------------------------------------------------------------------------------------------------------------ (4) neural network that the gate does not cover
@pytest.mark.xfail(strict=True, reason="DEFECT PIN D11 (medium, scope: an unlisted trainable neural path): the registered backtest forecaster 'deep_representation' (src/strategies/representation.py) trains an AUTOENCODER or contrastive encoder "
                   "on return windows in every refit and is not behind the gate, under the default enforce, with no ladder. gate.neural_kinds() itself lists autoencoder / ae / vae as neural kinds for the ML path, and it is "
                   "registered beside deep_window, shares its window code and is reachable through POST /api/backtest (models: [{name: deep_representation}]: the route accepts any registered name; it is not in the page's picklist). It is not in the docs' list of ungated paths either (unlisted bypass). Fix: gate.guard_data(...) in DeepRepresentation.forecast")
def test_deep_representation_trains_an_autoencoder_without_a_ladder_under_the_default_enforce(bundle, monkeypatch):
    calls = []
    import src.strategies.representation as rep

    def stub(X, kind, embed_dim, hidden, epochs, seed=0):
        calls.append(kind)
        return {"encode": lambda Z: np.zeros((len(Z), embed_dim))}

    monkeypatch.setattr(rep, "train_encoder", stub)
    m = MODELS.create("deep_representation", min_train=900, epochs=1)
    with pytest.raises(ValueError, match="benchmark ladder"):
        m.forecast(bundle)
    assert calls == []


def test_deep_representation_really_does_train_a_network_when_not_stubbed(bundle):
    """Evidence for D11: real run, no ladder, default enforce (no env flag): the autoencoder is fitted and a forecast comes back."""
    assert os.environ.get("QUANT_BENCHMARK_GATE") in (None, "")
    f = MODELS.create("deep_representation", min_train=1100, epochs=1, refit_every=252).forecast(bundle)
    assert f.mean.stack().dropna().size > 0
    assert gate.read_events(gate.app_root(), 10) == []                                                   # and the gate never saw it


# Every place in src that builds a neural network, classified. A new torch / sklearn-MLP user outside this table fails the inventory test below.
GATED = {"src/strategies/deep.py": "deep_window (gate.guard_data); chronos/timesfm in the same file are zero-shot pre-trained models: nothing is trained, NOT gated, not documented",
         "src/ml/models.py": "model factory (gate.guard_model)", "src/ml/experiments.py": "run_experiment (gate.guard)", "src/webapp/training_api.py": "training_api.prepare", "src/webapp/ml_api.py": "ML API routes",
         "src/ml/cli.py": "CLI --benchmark-gate"}
ML_PATH = {"src/ml/deep/", "src/ml/graph.py", "src/ml/rl/", "src/ml/catalog_extra.py", "src/ml/model_report.py", "src/ml/provenance.py", "src/ml/resources.py", "src/ml/verification.py", "src/webapp/api.py", "src/utils/resources.py",
           "src/__init__.py", "src/books/catalog.py", "src/models/deep_forecast.py", "src/models/deep_family.py", "src/models/deep_sequence.py", "src/models/explain.py"}
# network builders reached ONLY through the gated entry points above (deep_forecast.train_and_predict is called by strategies/deep.py and nothing else; deep_family / deep_sequence are builders used by it) or not trainers (explain, catalog text)
DOCUMENTED_OUTSIDE = {"src/distributional/neural.py": "distributional MDN / ProbabilisticNN on platform returns (16x16 MLPs): documented, ungated",
                      "src/distributional/__init__.py": "(same package)", "src/network/gnn.py": "network GNN: the Network tab's route trains it on a SIMULATED task only: documented, ungated",
                      "src/derivatives/deep_hedging.py": "deep hedging on SIMULATED GBM paths: documented, ungated", "src/mathlib/neuralsde.py": "neural SDE on simulated paths: documented, ungated",
                      "src/models/generative.py": "Scenarios wgan_gp / factor_vae: documented, ungated", "src/models/diffusion.py": "Scenarios diffusion: documented, ungated",
                      "src/mathlib/signatures.py": "(path signatures: numpy, mentions torch only in text)"}
UNLISTED = {"src/strategies/representation.py": "deep_representation (via models/representation.py): trains an autoencoder / contrastive encoder: UNLISTED BYPASS (D11)",
            "src/models/representation.py": "the encoder trainer used by deep_representation",
            "src/strategies/factor_models.py": "ml_factor_model kind=mlp: sklearn MLPRegressor, 8 hidden units: NOT in gate.neural_kinds() (the ML path treats sklearn MLPs as the ladder's own nonlinear rung): small, not 'complex'; undocumented",
            "src/models/graph_forecast.py": "graph attention forecaster: train_and_predict_graph has no caller in src or scripts (library only): unlisted, not reachable from the app",
            "src/models/pinn.py": "physics-informed nets: not imported by any route (library only): unlisted, not reachable from the app",
            "src/rl/deep.py": "DQN/DDPG/TD3/SAC/PPO in torch: library only (tests, scripts); not imported by any route: unlisted"}


def test_inventory_every_neural_trainer_in_src_is_classified():
    pattern = re.compile(r"import torch|from torch|import tensorflow|import keras|sklearn\.neural_network|MLPRegressor|MLPClassifier")
    found = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py") if pattern.search(p.read_text(errors="replace")))
    known = set(GATED) | set(DOCUMENTED_OUTSIDE) | set(UNLISTED)
    unknown = [f for f in found if f not in known and not any(f.startswith(p) if p.endswith("/") else f == p for p in ML_PATH) and f != "src/mllab/core.py"]
    assert unknown == [], f"neural trainers not classified by the round-8 inventory: {unknown}"


def test_the_docs_list_of_ungated_paths_omits_deep_representation_and_the_zero_shot_models():
    """Evidence for D11: the gate's own list of what it does not cover (docs, KNOWN_LIMITATIONS, gate.py) never names deep_representation, chronos or timesfm."""
    text = (ROOT / "docs" / "alpha_ml_lab.md").read_text() + (ROOT / "KNOWN_LIMITATIONS.md").read_text() + (ROOT / "src" / "mllab" / "gate.py").read_text()
    assert "deep_representation" not in text and "timesfm" not in text
