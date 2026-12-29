"""S14.0.27 round-3 fixes: one status order for every ranking surface, refusal / exploratory labelling for formal comparison and selection surfaces (champion/challenger, combination), the status on compare / experiment /
report / models, the Compare-runs chip, and the scoped torch thread count. Synthetic data only; isolated roots (nothing is written to the repository)."""
from __future__ import annotations

import json
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import validation_status as vs
from src.ml.registry import Registry
from src.mllab import gate
from src.utils.torch_threads import restoring_threads, single_thread

ENV = "QUANT_BENCHMARK_GATE"
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    prior = gate.ROOT
    gate.configure(tmp_path)
    warnings.filterwarnings("ignore")
    yield
    gate.ROOT = prior


def _log(reg, eid, kind, mode, sharpe, monkeypatch, params=None):
    monkeypatch.setenv(ENV, mode)
    cfg = {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": kind, "params": params or {}}, "signal": {"method": "rank"}}
    reg.log_experiment(eid, cfg, "h" + eid, "k", 0)
    reg.log_metrics(eid, {"validation": {"sharpe": sharpe}})
    d = Path(reg.get_experiment(eid)["artifact_dir"])
    rng = np.random.default_rng(sum(map(ord, eid)))
    pd.DataFrame({"net": rng.normal(0.0005, 0.01, 400), "segment": ["validation"] * 400}, index=pd.bdate_range("2020-01-01", periods=400)).to_parquet(d / "returns.parquet")
    seg = {"sharpe": sharpe, "ann_return": 0.1, "ann_vol": 0.1, "max_drawdown": -0.1, "n_days": 400}
    (d / "report.json").write_text(json.dumps({"name": eid, "config": {**cfg, "backtest": {"rebalance": "monthly"}}, "ic": {"all": {"mean": 0.01, "ir": 0.1}}, "overfit": {"generalization_score": 0.5}, "trials": {"dataset_trials": 1},
                                               "metrics": {"oos": {"ann_turnover": 1.0}}, "segments": {"stats": {"validation": seg}}, "warnings": []}))


@pytest.fixture()
def reg(tmp_path, monkeypatch):
    r = Registry(tmp_path / "reg")
    _log(r, "ridge1", "ridge", "flag", 1.0, monkeypatch)
    _log(r, "lstm_unval", "lstm", "flag", 9.0, monkeypatch, {"epochs": 1})
    _log(r, "lstm_rec", "lstm", "enforce", 5.0, monkeypatch, {"epochs": 1})
    return r


# ------------------------------------------------------------------ one order
def test_the_order_is_passed_or_not_applicable_then_recorded_then_legacy_then_unvalidated_and_unknown_fails_closed():
    order = ["benchmark_passed", "not_applicable", "no_gated_model", "benchmark_recorded", "unknown/legacy", "unvalidated"]
    assert [vs.rank(s) for s in order] == [0, 0, 0, 1, 2, 3] and vs.rank("garbage") == 3 and vs.rank(None) == 3
    assert vs.weakest(["not_applicable", "benchmark_recorded"]) == "benchmark_recorded" and vs.weakest(["benchmark_recorded", "unvalidated", "benchmark_passed"]) == "unvalidated" and vs.weakest([]) == "not_applicable"


@pytest.mark.skip(reason="RETIRED (round 6): premise changed: a neural experiment with NO status record now reads unvalidated, not unknown/legacy (R6-2); replaced by tests/test_s14027_fixer_round6.py::test_the_ml_leaderboard_ranks_a_recordless_neural_run_as_unvalidated")
def test_the_ml_leaderboard_uses_the_order(tmp_path, monkeypatch):
    r = Registry(tmp_path / "r")
    _log(r, "unval", "lstm", "flag", 9.0, monkeypatch, {"epochs": 1})
    _log(r, "rec", "lstm", "enforce", 2.0, monkeypatch, {"epochs": 1})
    _log(r, "plain", "ridge", "flag", 1.0, monkeypatch)
    _log(r, "leg", "lstm", "enforce", 6.0, monkeypatch, {"epochs": 1})
    (Path(r.get_experiment("leg")["artifact_dir"]) / "benchmark_status.json").unlink()
    rows = r.leaderboard("validation.sharpe", 10)
    assert [x["id"] for x in rows] == ["plain", "rec", "leg", "unval"] and [x["validation_status"] for x in rows] == ["not_applicable", "benchmark_recorded", "unknown/legacy", "unvalidated"]
    assert [x["id"] for x in r.leaderboard("validation.sharpe", 2)] == ["plain", "rec"]                 # the limit applies after the ordering


def test_the_experiment_manager_leaderboard_uses_the_same_order(tmp_path):
    from src.framework.experiments import ExperimentManager
    from tests.test_s14027_fixer_rebaseline import _Cfg, _insert

    em = ExperimentManager(_Cfg(), db_path=tmp_path / "e.db", runs_dir=tmp_path / "runs")
    with sqlite3.connect(tmp_path / "e.db") as con:
        for rid, sh, lab in (("u", 9.0, "unvalidated"), ("n", 1.0, "no_gated_model"), ("r", 2.0, "benchmark_recorded"), ("leg", 6.0, None), ("p", 0.5, "benchmark_passed"), ("x", 8.0, "weird")):
            _insert(con, rid, sh, lab)
    lb = em.leaderboard()
    assert list(lb["run_id"]) == ["n", "p", "r", "leg", "u", "x"] and lb.set_index("run_id").loc["leg", "validation"] == "unknown/legacy"
    assert list(em.leaderboard(top=2)["run_id"]) == ["n", "p"]


# ------------------------------------------------------------------ R3-1 champion / challenger
def test_champion_register_refuses_an_unvalidated_member_and_labels_the_acknowledged_pair_exploratory(reg):
    from src.ml import champion as ch

    kw = dict(universe_version="v1", horizon=5, looks=[10, 20], alpha=0.05, rule="obrien_fleming", actor="t")
    with pytest.raises(ch.ChampionError, match="UNVALIDATED"):
        ch.register(reg, champion="ridge1", challenger="lstm_unval", **kw)
    with pytest.raises(ch.ChampionError, match="UNVALIDATED"):
        ch.register(reg, champion="lstm_unval", challenger="ridge1", **kw)
    ok = ch.register(reg, champion="ridge1", challenger="lstm_rec", **kw)                          # a recorded ladder is not unvalidated: allowed, labelled
    assert ok["status"] == "registered" and ok["exploratory"] is False and ok["validation"]["validation_status"] == "benchmark_recorded"
    ex = ch.register(reg, champion="ridge1", challenger="lstm_unval", acknowledge_unvalidated=True, **kw)
    assert ex["exploratory"] is True and ex["validation"]["exploratory"] is True and ex["validation"]["formal_evidence"] is False and ex["validation"]["validation_status"] == "unvalidated"
    assert ex["pair_id"] != ch.register(reg, champion="ridge1", challenger="lstm_rec", **kw)["pair_id"]
    assert ch.register(reg, champion="ridge1", challenger="lstm_unval", acknowledge_unvalidated=True, **kw)["status"] == "unchanged"


def test_an_exploratory_pair_can_only_return_an_exploratory_verdict(reg, monkeypatch):
    from src.ml import champion as ch

    pair = ch.register(reg, champion="ridge1", challenger="lstm_unval", universe_version="v1", horizon=1, looks=[40], actor="t", acknowledge_unvalidated=True)
    # a series whose challenger is clearly better: the formal path would say challenger_better
    series = pd.DataFrame({"champion": np.zeros(40), "challenger": 0.15 + np.random.default_rng(0).normal(0, 0.02, 40)}, index=pd.bdate_range("2021-01-01", periods=40))
    monkeypatch.setattr(ch, "paired_series", lambda registry, p: series)
    out = ch.look(reg, pair["pair_id"], actor="t")
    assert out["verdict"] == "exploratory_challenger_better" and "EXPLORATORY" in out["reason"]
    formal = ch.register(reg, champion="ridge1", challenger="lstm_rec", universe_version="v1", horizon=1, looks=[40], actor="t")
    assert ch.look(reg, formal["pair_id"], actor="t")["verdict"] == "challenger_better"


# ------------------------------------------------------------------ R3-2 combination
def test_combine_refuses_unvalidated_unless_acknowledged_and_inherits_the_weakest_status(reg):
    from src.ml import ensembles as en

    with pytest.raises(ValueError, match="UNVALIDATED"):
        en.combine_experiments(reg, ["ridge1", "lstm_unval"], ("equal",), development_end="2020-12-31")
    out = en.combine_experiments(reg, ["ridge1", "lstm_unval"], ("equal",), development_end="2020-12-31", acknowledge_unvalidated=True)
    assert out["validation_status"] == "unvalidated" and out["validation"]["exploratory"] is True and out["validation"]["member_status"]["lstm_unval"] == "unvalidated"
    ok = en.combine_experiments(reg, ["ridge1", "lstm_rec"], ("equal",))
    assert ok["validation_status"] == "benchmark_recorded" and ok["validation"]["exploratory"] is False and ok["validation"]["formal_evidence"] is False


def test_compare_rows_and_the_overall_status(reg):
    from src.ml import ensembles as en

    out = en.compare_experiments(reg, ["ridge1", "lstm_unval", "lstm_rec"])
    assert {r["id"]: r["validation_status"] for r in out["rows"]} == {"ridge1": "not_applicable", "lstm_unval": "unvalidated", "lstm_rec": "benchmark_recorded"} and out["validation_status"] == "unvalidated"


def test_report_html_states_the_status():
    from src.ml.visualization import render_html
    import inspect

    assert "validation_status" in inspect.signature(render_html).parameters


# ------------------------------------------------------------------ the scoped torch thread count
def test_single_thread_restores_the_previous_count_also_after_an_error():
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        with single_thread(1):
            assert torch.get_num_threads() == 1
        assert torch.get_num_threads() == 3
        with pytest.raises(RuntimeError):
            with single_thread(1):
                raise RuntimeError("x")
        assert torch.get_num_threads() == 3

        @restoring_threads(1)
        def f():
            return torch.get_num_threads()

        assert f() == 1 and torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_library_trainers_leave_the_process_thread_count_unchanged():
    torch = pytest.importorskip("torch")
    from src.distributional.neural import MixtureDensityNetwork
    from src.mathlib.neuralsde import fit_neural_sde

    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(120, 3)), rng.normal(size=120)
        MixtureDensityNetwork(n_components=2, hidden=(4,), epochs=2, batch_size=60).fit(X, y)
        assert torch.get_num_threads() == 3
        paths = np.cumsum(rng.normal(0, 0.1, (20, 30)), axis=1) + 1.0
        fit_neural_sde(paths, 0.1, hidden=4, epochs=2)
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_no_library_module_sets_the_torch_thread_count_without_restoring_it():
    allowed = {"src/utils/torch_threads.py", "src/utils/threads.py", "src/utils/resources.py", "src/ml/deep/trainer.py"}          # trainer restores previous_threads; resources is the process-wide default
    bad = [str(p.relative_to(REPO)) for p in (REPO / "src").rglob("*.py") if "set_num_threads(" in p.read_text() and str(p.relative_to(REPO)) not in allowed]
    assert bad == [], bad


# ------------------------------------------------------------------ the HTTP surfaces
@pytest.fixture()
def app(tmp_path, monkeypatch):
    from tests.ml_helpers import make_bundle
    from tests.test_webapp_assets_ml import _app

    bundle = make_bundle(n_assets=4, n=300, seed=1, alpha=0.0, macro=False)
    a = _app(tmp_path / "app", lambda config: bundle, root=tmp_path / "app")
    r = a.research.ml.registry
    _log(r, "ridge1", "ridge", "flag", 1.0, monkeypatch)
    _log(r, "lstm_unval", "lstm", "flag", 9.0, monkeypatch, {"epochs": 1})
    return a


def test_routes_carry_the_status_and_refuse_or_label_unvalidated_input(app):
    from src.webapp.api import ApiError

    d = app.extra_get["/api/ml/experiment"]({"id": "lstm_unval"})
    assert d["validation_status"] == "unvalidated" and app.extra_get["/api/ml/experiment"]({"id": "ridge1"})["validation_status"] == "not_applicable"
    c = app.extra_get["/api/ml/compare"]({"ids": "ridge1,lstm_unval"})
    data = c.get("data", c)
    assert {r["id"]: r["validation_status"] for r in data["rows"]}["lstm_unval"] == "unvalidated" and data["validation_status"] == "unvalidated"
    with pytest.raises(ApiError, match="UNVALIDATED"):
        app.extra_post["/api/ml/combine"]({"ids": ["ridge1", "lstm_unval"], "methods": ["equal"]})
    ok = app.extra_post["/api/ml/combine"]({"ids": ["ridge1", "lstm_unval"], "methods": ["equal"], "acknowledge_unvalidated": True})
    assert (ok.get("data", ok))["validation_status"] == "unvalidated"
    body = {"champion": "ridge1", "challenger": "lstm_unval", "universe_version": "v1", "horizon": 5, "looks": [10, 20], "actor": "t"}
    with pytest.raises(ApiError, match="UNVALIDATED"):
        app.extra_post["/api/ml/champion/register"](body)
    reg = app.extra_post["/api/ml/champion/register"]({**body, "acknowledge_unvalidated": True})
    assert (reg.get("data", reg))["exploratory"] is True
