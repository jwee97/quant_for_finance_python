"""INDEPENDENT verification of S14.0.27 against the AMENDED text: can an UNVALIDATED (exploratory / opted-down) neural result be represented as validated, enter strategy selection, become promotion eligible or
launder its eligibility downstream? Real runs of the framework pipeline with a deep_window forecaster on a synthetic bundle (tiny network, one epoch), the experiment database, the model registry and the experiment DAG's label
algebra.

The verifier wrote none of the code. Controls pass; defects are STRICT xfail pins that fail under ``--runxfail`` for the stated reason. Synthetic prices only; no protected holdout is read.
"""
from __future__ import annotations

import json
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import policy as bp
from src.experiment import inheritance as inh
from src.experiment import tiers
from src.experiment.verdict import EnvironmentRestrictions, judge
from src.framework import Pipeline, bundle_from_prices, load_library
from src.framework.experiments import ExperimentManager
from src.framework.pipeline import PipelineSpec
from src.mllab import gate
from src.ops.store import ModelRegistry
from src.utils.config import load_config

ENV = "QUANT_BENCHMARK_GATE"
SPEC = {"name": "s14027_probe", "models": [{"name": "deep_window", "params": {"kind": "fnn", "min_train": 504, "refit_every": 252, "max_epochs": 1, "patience": 1}}]}


def _bundle():
    rng = np.random.default_rng(1)
    n, cols = 1400, ["A", "B", "C", "D"]
    idx = pd.bdate_range("2012-01-01", periods=n)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0003, 0.01, (n, 4)), axis=0), index=idx, columns=cols)
    vol = pd.DataFrame(rng.uniform(1e6, 5e6, prices.shape), index=idx, columns=cols)
    return bundle_from_prices(prices, volume=vol, high=prices * 1.005, low=prices * 0.995, asset_class={c: "equity" for c in cols}, name="s14027")


@pytest.fixture(scope="module")
def bundle():
    load_library()
    return _bundle()


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    prior = gate.ROOT
    gate.configure(tmp_path)
    warnings.filterwarnings("ignore")
    yield tmp_path
    gate.ROOT = prior


def _run(tmp_path, bundle, mode):
    """Run the experiment manager with the neural spec under ``mode`` ('flag' or 'enforce' with a recorded ladder); returns (manager, run_id, panel validation label)."""
    cfg = load_config()
    em = ExperimentManager(cfg, db_path=tmp_path / "e.db", runs_dir=tmp_path / "runs")
    em.run(PipelineSpec.from_dict(SPEC), bundle, validate=False)
    rid = em.leaderboard().iloc[0]["run_id"]
    return em, rid


# ------------------------------------------------------------------------------------------------------------------ the gate at the strategy layer (controls)
def test_default_refuses_the_neural_forecaster_without_a_ladder(root, bundle):
    with pytest.raises(ValueError, match="benchmark ladder"):
        Pipeline(PipelineSpec.from_dict(SPEC), load_config(), bundle).run(validate=False)


def test_operator_floor_refuses_it_too_and_the_refusal_is_logged(root, bundle, monkeypatch):
    monkeypatch.setenv(ENV, "enforce")
    with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE=enforce"):
        Pipeline(PipelineSpec.from_dict(SPEC), load_config(), bundle).run(validate=False)
    assert any(e.get("status") == "refused" for e in gate.read_events(root))


def test_explicit_flag_runs_and_the_in_memory_forecast_panel_is_labelled_unvalidated(root, bundle, monkeypatch):
    monkeypatch.setenv(ENV, "flag")
    res = Pipeline(PipelineSpec.from_dict(SPEC), load_config(), bundle).run(validate=False)
    lab = res.model_forecasts["deep_window"].validation
    assert lab["validation_status"] == "unvalidated" and lab["promotion_eligible"] is False and "UNVALIDATED" in lab["label"]


# ------------------------------------------------------------------------------------------------------------------ laundering through the experiment database and the model registry
@pytest.mark.xfail(strict=True, reason="PIN L1: ExperimentManager.record() persists no benchmark / validation label: a run whose neural forecaster was trained opted-down WITHOUT a ladder (panel.validation = "
                   "'unvalidated') is stored in the runs table, meta.json and the leaderboard (ranked by Sharpe / deflated Sharpe, the platform's strategy-selection surface) with no trace of 'unvalidated'")
def test_pin_the_experiment_database_keeps_the_unvalidated_label(root, bundle, monkeypatch, tmp_path_factory):
    monkeypatch.setenv(ENV, "flag")
    d = tmp_path_factory.mktemp("exp")
    em, rid = _run(d, bundle, "flag")
    meta = (d / "runs" / rid / "meta.json").read_text().lower()
    con = sqlite3.connect(d / "e.db")
    dump = json.dumps([list(r) for r in con.execute("select * from runs")], default=str).lower()
    cols = [r[1] for r in con.execute("pragma table_info(runs)")]
    assert "unvalidated" in meta or "unvalidated" in dump or any("valid" in c or "benchmark" in c for c in cols), "the stored run carries no benchmark / validation status"


@pytest.mark.parametrize("mode", ["flag_without_ladder", "enforce_with_a_ladder_that_exists"])
@pytest.mark.xfail(strict=True, reason="PIN L2: ops.store.ModelRegistry.register_run() + promote(name, version, 'production') (CLI `quant registry register-run / promote`) has no benchmark check: a run that contains a neural "
                   "forecaster trained UNVALIDATED (flag, no ladder), or trained under enforce with only a ladder record (the network was never compared with it; policy ml.forward_return.neural says "
                   "promotion-ineligible), is registered and promoted to production without any refusal")
def test_pin_the_model_registry_refuses_to_promote_a_neural_strategy_without_a_passed_benchmark(root, bundle, monkeypatch, tmp_path_factory, mode):
    d = tmp_path_factory.mktemp("reg")
    if mode == "flag_without_ladder":
        monkeypatch.setenv(ENV, "flag")
    else:
        from tests.gate_helpers import record_real_ladder
        record_real_ladder(root, (21,), prices=bundle.prices)
    em, rid = _run(d, bundle, mode)
    reg = ModelRegistry(d / "models.db")
    version = reg.register_run(em, rid, name="s14027_probe")
    with pytest.raises(Exception):                                                                       # any refusal (ValueError / PermissionError) is acceptable
        reg.promote("s14027_probe", version, "production", "verifier probe")


# ------------------------------------------------------------------------------------------------------------------ laundering through the experiment DAG's label algebra
POL = "ml.forward_return.neural"
PERM = EnvironmentRestrictions.from_environ({})
ENF = EnvironmentRestrictions.from_environ({ENV: "enforce"})


def _chain(env=PERM, mode="exploratory"):
    _, raw = judge("s", "data.snapshot", [], "h0", None, env=env)
    v, fe = judge("fe", "forecast.ml_neural", [raw], "h1", mode, policy_id=POL, env=env)
    assert not v.refused
    return raw, fe


def test_neutral_library_nodes_pass_an_exploratory_lineage_through_any_depth():
    _, fe = _chain()
    art = fe
    for i in range(4):                                                                                   # four neutral adapters / operators in a row
        comp = ("adapter.artifact_from_report", "features.build", "risk.historical", "adapter.manifest_from_experiment")[i]
        v, art = judge(f"n{i}", comp, [art], f"p{i}", None, env=PERM)
        assert not v.refused and art.label.tier == "exploratory" and art.label.claim_bearing is True and art.label.taint
    v, pc = judge("pc", "portfolio.construct", [art], "pp", "exploratory", env=PERM)
    assert pc.label.tier == "exploratory"
    v, bad = judge("pcf", "portfolio.construct", [art], "pp2", "formal", env=PERM)                       # a formal consumer of the laundered lineage is refused
    assert v.refused and bad is None


def test_a_mixed_formal_and_exploratory_lineage_takes_the_weakest_tier():
    raw, fe = _chain()
    _, ff = judge("ff", "forecast.ml_neural", [raw], "h2", "formal", policy_id=POL, env=PERM)
    v, joined = judge("join", "features.build", [ff, fe], "hj", None, env=PERM)
    assert joined.label.tier == "exploratory"
    v, joined2 = judge("join2", "features.build", [fe, ff], "hj2", None, env=PERM)
    assert joined2.label.tier == "exploratory"


def test_the_same_exploratory_artifact_is_refused_when_the_environment_is_stricter():
    _, fe = _chain(PERM)
    v, _ = judge("n", "features.build", [fe], "p", None, env=ENF)                                        # cache-style re-use of the labelled artifact under the operator floor
    assert v.refused
    v, _ = judge("n", "features.build", [fe], "p", None, env=EnvironmentRestrictions.from_environ({ENV: "ENFORCE"}))     # an invalid value is refused here (fail closed)
    assert v.refused


def test_tier_plan_inherits_through_library_nodes_and_blocks_a_formal_node_downstream():
    order = ["d", "fe", "lib1", "lib2", "ff"]
    parents = {"fe": ["d"], "lib1": ["fe"], "lib2": ["lib1"], "ff": ["lib2"]}
    gates = {"fe": POL, "ff": POL}
    out, problems = tiers.plan(order, parents, gates, {"fe": "exploratory", "ff": "formal"})
    assert out["lib2"]["tier"] == "exploratory" and out["lib2"]["claim_bearing"] is True and out["lib2"]["promotion_eligible"] is False
    assert [p[0] for p in problems] == ["taint_conflict"]


@pytest.mark.xfail(strict=True, reason="PIN L3: the DAG component data.ml_experiment_report ('Stored ML experiment report': a run of the ML registry, whose model may be an UNVALIDATED neural network) is classified a "
                   "raw_data_source, so its output is label 'unclaimed' with no taint; a formal portfolio.construct -> execution.simulate chain over it is certified tier 'formal' (promotion_eligible by tier). "
                   "The experiment's own benchmark_status.json (unvalidated / neural member) is never turned into a data flag or a claim")
def test_pin_a_stored_unvalidated_ml_experiment_cannot_enter_the_dag_as_unclaimed_data_and_become_formal():
    v, rep = judge("report", "data.ml_experiment_report", [], "h-report", None, env=PERM)
    v2, pc = judge("pc", "portfolio.construct", [rep], "h-pc", "formal", env=PERM)
    v3, ex = judge("ex", "execution.simulate", [pc], "h-ex", "formal", env=PERM) if pc is not None else (None, None)
    laundered = rep.label.claim_bearing is False and ex is not None and ex.label.tier == "formal"
    assert not laundered, "an ML experiment report enters unclaimed and the downstream chain is certified formal"


@pytest.mark.xfail(strict=True, reason="PIN L4: assets.strategy_runs.run_strategy (the engine behind the web backtest / strategy routes) returns compact_result(): metrics, equity, deflated Sharpe, warnings. A neural forecaster trained "
                   "opted-down with no ladder (QUANT_BENCHMARK_GATE=flag, forecast panel labelled 'unvalidated') yields a payload with no validation / benchmark label at all: the user sees a strategy "
                   "result indistinguishable from a validated one")
def test_pin_the_strategy_run_payload_carries_the_unvalidated_label(root, bundle, monkeypatch):
    from src.assets.strategy_runs import run_strategy

    monkeypatch.setenv(ENV, "flag")
    out = run_strategy(bundle, load_config(), "deep_window", {"kind": "fnn", "min_train": 504, "refit_every": 252, "max_epochs": 1, "patience": 1}, validate=False)
    assert "unvalidated" in json.dumps(out, default=str).lower(), "no benchmark / validation label in the strategy-run payload"
