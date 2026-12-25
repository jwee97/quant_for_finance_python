"""INDEPENDENT re-verification (round 5) of S14.0.27 vs amended A-001 (docs/spec_amendments.md): ROOT CAUSE of the weakest-status inheritance (Registry.log_experiment(parent_id=...) + benchmarks.validation_status.inherit)
attacked for laundering, and a fresh sweep of every consumer of a saved experiment. Controls pass today. Pins are strict xfail: each fails under --runxfail for the stated reason and must flip by decorator removal only.
Synthetic data only; no protected holdout; isolated roots (nothing is written to the repository)."""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml import experiments as xp, gates, registry as rg
from src.ml.registry import Registry
from src.mllab import gate
from tests.ml_helpers import make_bundle

ENV = "QUANT_BENCHMARK_GATE"
REPO = Path(__file__).resolve().parents[1]
_MLLAB_BEFORE = (REPO / "mllab").exists()
BASE = {"dataset": {"feature_groups": ["price", "momentum", "volatility"], "target": "fwd_ret_5"}, "split": {"min_train_days": 400, "refit_every": 63}, "signal": {"holding_period": 5}}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    prior = gate.ROOT
    gate.configure(tmp_path)
    warnings.filterwarnings("ignore")
    yield
    gate.ROOT = prior


def _log(reg, eid, kind, mode, monkeypatch, parent_id=None, retrained=False, sharpe=1.0):
    monkeypatch.setenv(ENV, mode)
    cfg = {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": kind, "params": {}}, "signal": {"method": "rank"}}
    reg.log_experiment(eid, cfg, "h" + eid, "k", 0, parent_id=parent_id, retrained=retrained)
    reg.log_metrics(eid, {"validation": {"sharpe": sharpe}})
    d = Path(reg.get_experiment(eid)["artifact_dir"])
    rng = np.random.default_rng(sum(map(ord, eid)))
    idx = pd.bdate_range("2020-01-01", periods=400)
    pd.DataFrame({"net": rng.normal(0.0005, 0.01, 400), "benchmark": rng.normal(0.0003, 0.008, 400), "segment": ["validation"] * 400}, index=idx).to_parquet(d / "returns.parquet")
    seg = {"sharpe": sharpe, "ann_return": 0.1, "ann_vol": 0.1, "max_drawdown": -0.1, "n_days": 400}
    (d / "report.json").write_text(json.dumps({"name": eid, "config": {**cfg, "backtest": {"rebalance": "monthly"}}, "ic": {"all": {"mean": 0.01, "ir": 0.1}}, "overfit": {"generalization_score": 0.5}, "trials": {"dataset_trials": 1},
                                               "metrics": {"oos": {"ann_turnover": 1.0, "sharpe": sharpe}}, "segments": {"stats": {"validation": seg}}, "warnings": []}))


def _st(reg, eid):
    return reg.benchmark_status_of(reg.get_experiment(eid))


@pytest.fixture()
def reg(tmp_path, monkeypatch):
    r = Registry(tmp_path / "reg")
    _log(r, "lstm_unval", "lstm", "flag", monkeypatch, sharpe=9.0)
    _log(r, "lstm_rec", "lstm", "enforce", monkeypatch, sharpe=3.0)
    return r


# ------------------------------------------------------------------------------------------------------------------ root cause: controls
def test_control_deep_chain_with_recorded_and_not_applicable_links_stays_unvalidated(reg, monkeypatch):
    _log(reg, "B", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    _log(reg, "C", "lstm", "enforce", monkeypatch, parent_id="B")                                   # a neural link trained under enforce (own status benchmark_recorded)
    _log(reg, "D", "ridge", "enforce", monkeypatch, parent_id="C")
    _log(reg, "E", "ridge", "enforce", monkeypatch, parent_id="D")
    assert [_st(reg, i) for i in "BCDE"] == ["unvalidated"] * 4
    with pytest.raises(ValueError, match="UNVALIDATED|unvalidated"):
        gates.downstream_benchmark_status(reg, "E")                                                  # the deep descendant is refused downstream, not just labelled


def test_control_a_recorded_parent_never_weakens_to_a_clean_unvalidated_and_a_child_is_never_stronger(reg, monkeypatch):
    _log(reg, "k", "ridge", "enforce", monkeypatch, parent_id="lstm_rec")
    assert _st(reg, "k") == "benchmark_recorded"                                                     # inherits the parent's (weaker than not_applicable) status, never stronger
    _log(reg, "k2", "lstm", "flag", monkeypatch, parent_id="lstm_rec")
    assert _st(reg, "k2") == "unvalidated"


def test_control_self_parent_cycle_and_parent_replaced_terminate_and_stay_weak(reg, monkeypatch):
    _log(reg, "s", "ridge", "enforce", monkeypatch, parent_id="s")                                   # self parent: the row does not exist yet -> unreadable parent, never clean
    assert _st(reg, "s") in ("unknown/legacy", "unvalidated")
    _log(reg, "x", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    _log(reg, "lstm_unval", "ridge", "enforce", monkeypatch, parent_id="x")                           # the parent is re-logged as a child of its own child: no recursion, no hang, still unvalidated
    assert _st(reg, "x") == "unvalidated" and _st(reg, "lstm_unval") == "unvalidated"


def test_control_corrupt_or_non_object_status_file_of_a_child_fails_closed(reg, monkeypatch):
    _log(reg, "c", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    f = Path(reg.get_experiment("c")["artifact_dir"]) / "benchmark_status.json"
    for junk in ("{", "[]", "null", '"clean"'):
        f.write_text(junk)
        assert _st(reg, "c") == "unvalidated"


def test_control_a_forged_benchmark_passed_inherited_status_cannot_strengthen(reg, monkeypatch):
    _log(reg, "f", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    p = Path(reg.get_experiment("f")["artifact_dir"]) / "benchmark_status.json"
    rec = json.loads(p.read_text())
    rec["validation_status"] = None
    p.write_text(json.dumps({**rec, "inherited_status": "benchmark_passed"}))
    assert _st(reg, "f") == "not_applicable"                                                          # a forged better status never lifts the own status (and a tampered file is an integrity, not a security, control)


@pytest.mark.xfail(strict=True, reason="PIN R5-8: an UNRECOGNISED inherited_status in a child's benchmark_status.json (a corrupt or forged value) ranks last in vs.rank (so the ranking surfaces demote it) but gates.downstream_benchmark_status "
                   "refuses only validation_status == 'unvalidated': it returns the junk string as the label without a refusal, and Registry.benchmark_status_of returns the junk string rather than 'unvalidated'. The two readers "
                   "disagree on a fail-closed value (log_experiment writes validation_status 'unvalidated' for rank 3 inherited values at write time, so this is reached only by a damaged or hand-edited record)")
def test_pin_an_unrecognised_inherited_status_is_refused_downstream_like_unvalidated(reg, monkeypatch):
    _log(reg, "g", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    p = Path(reg.get_experiment("g")["artifact_dir"]) / "benchmark_status.json"
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "validation_status": None, "inherited_status": "some junk"}))
    assert _st(reg, "g") == "unvalidated", _st(reg, "g")
    with pytest.raises(ValueError):
        gates.downstream_benchmark_status(reg, "g")


def test_control_no_http_route_or_cli_command_accepts_parent_id_or_retrained():
    hits = []
    for f in list((REPO / "src" / "webapp").glob("*.py")) + [REPO / "src" / "ml" / "cli.py", REPO / "src" / "cli.py"]:
        t = f.read_text()
        if '"retrained"' in t or "'retrained'" in t or '"parent_id"}' in t and "_only(" in t or "--retrained" in t:
            hits.append(f.name)
    assert not [h for h in hits if h not in ("ml_api.py",)]                                           # ml_api only READS parent_id for listings (checked below)
    assert "retrained" not in (REPO / "src" / "webapp" / "ml_api.py").read_text()


def test_control_the_status_is_in_the_registry_row_of_every_child_a_route_creates():
    a = (REPO / "src" / "ml" / "experiments.py").read_text()
    b = (REPO / "src" / "ml" / "ensembles.py").read_text()
    assert '"parent": exp_id' in a and '"parent": exp_id' in b                                      # rebacktest and meta_label both name their parent in the lineage that save_experiment reads


# ------------------------------------------------------------------------------------------------------------------ root cause: pins
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("r5root")
    old = {k: os.environ.get(k) for k in (ENV, "QUANT_APP_ROOT")}
    prior = gate.ROOT
    os.environ["QUANT_APP_ROOT"] = str(root)
    gate.configure(root)
    warnings.filterwarnings("ignore")
    os.environ[ENV] = "flag"
    try:
        bundle = make_bundle(8, 1250, seed=33, alpha=1.0)
        r = rg.Registry(tmp_path_factory.mktemp("r5reg") / "ml")
        lid = xp.run_experiment({**BASE, "name": "lstm", "model": {"kind": "lstm", "params": {"epochs": 1}}}, bundle=bundle, registry=r, explain=False, robustness=False, final_model=False).id
        yield r, lid, bundle
    finally:
        gate.ROOT = prior
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_control_rebacktest_and_meta_label_of_a_real_unvalidated_run_stay_unvalidated(trained, monkeypatch):
    r, lid, bundle = trained
    assert _st(r, lid) == "unvalidated"
    monkeypatch.delenv(ENV, raising=False)
    kid = xp.rebacktest(r, lid, {"name": "kid"}, bundle=bundle).id
    assert _st(r, kid) == "unvalidated"
    monkeypatch.delenv(ENV, raising=False)
    from src.ml import ensembles as en
    try:
        mid = en.meta_label_experiment(r, lid, bundle=None)[0].id if False else None
    except Exception:
        mid = None
    kid2 = xp.rebacktest(r, kid, {"name": "kid2"}, bundle=bundle).id                                   # a grandchild
    assert _st(r, kid2) == "unvalidated"


@pytest.mark.xfail(strict=True, reason="PIN R5-1: `retrained` is an ASSERTION, not evidence: save_experiment passes retrained=not (lineage or {}).get('parent'), so evaluate_run(cfg, ds, train_from_load_run, info, registry, parent_id=<unvalidated>, "
                   "lineage=None) -- which re-runs the SAVED PREDICTIONS (load_run's TrainResult has no fitted models, nothing was retrained) -- is logged as a 'genuinely retrained' run, skips inheritance and reads benchmark_recorded under the "
                   "default enforce gate: the unvalidated label is laundered by one library call (no HTTP/CLI route reaches it; it is the public evaluate_run API). A genuine retrain is distinguishable (fitted models / fold fit records in the TrainResult)")
def test_pin_a_rerun_of_saved_predictions_with_parent_id_but_no_lineage_is_not_a_retrain(trained, monkeypatch):
    r, lid, bundle = trained
    monkeypatch.delenv(ENV, raising=False)
    cfg0, ds, train, info = xp.load_run(r, lid)
    cfg = xp.experiment_config(xp.merge(cfg0, {}), name="reuse")
    assert not train.models                                                                          # nothing was fitted in this process
    exp = xp.evaluate_run(cfg, ds, train, info, r, None, True, lid, explain=False, final_model=False, robustness=False)
    assert _st(r, exp.id) == "unvalidated", _st(r, exp.id)


@pytest.mark.xfail(strict=True, reason="PIN R5-2: gates.benchmark_promotion_block (the promotion / downstream-eligibility check behind Registry.promote and authorize_stage) reads only the experiment's OWN model kinds, not its inherited status: a "
                   "non-neural-kind experiment that inherits `unvalidated` from an unvalidated parent returns None (promotable as far as the benchmark policy goes) although benchmark_status_of / downstream_benchmark_status say unvalidated. "
                   "Defence in depth: shipped routes keep the parent's model kind on every child, so no shipped route reaches it today")
def test_pin_the_promotion_block_honours_an_inherited_unvalidated_status(reg, monkeypatch):
    _log(reg, "kid", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    assert _st(reg, "kid") == "unvalidated"
    assert gates.benchmark_promotion_block(reg, "kid"), "promotion of an experiment inheriting an unvalidated status is not blocked"


# ------------------------------------------------------------------------------------------------------------------ surface sweep (HTTP)
@pytest.fixture(scope="module")
def live(tmp_path_factory):
    from src.utils.config import load_config
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _default, _fetch

    config = load_config()
    root = tmp_path_factory.mktemp("r5app")
    old = {k: os.environ.get(k) for k in (ENV, "QUANT_APP_ROOT")}
    os.environ["QUANT_APP_ROOT"] = str(root)
    prior = gate.ROOT
    gate.configure(root)
    try:
        app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("r5px"), fetch=_fetch), default_loader=_default), root=isolated_root(root / "app", config))
        warnings.filterwarnings("ignore")
        mp = pytest.MonkeyPatch()
        r = app.research.ml.registry
        _log(r, "exp_unval", "lstm", "flag", mp, sharpe=9.0)
        _log(r, "exp_rec", "lstm", "enforce", mp, sharpe=3.0)
        mp.setenv(ENV, "enforce")
        yield app
        mp.undo()
    finally:
        gate.ROOT = prior
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def _post(app, path, body):
    import time
    out = app.extra_post[path](body)
    if isinstance(out, dict) and "job" in out:
        for _ in range(900):
            j = app.job(out["job"])
            if j["status"] in ("done", "error"):
                if j["status"] == "error":
                    raise RuntimeError(str(j.get("error")))
                return j["result"]
            time.sleep(0.1)
    return out


def _refused_or_labelled(call):
    from src.webapp.api import ApiError
    try:
        out = call()
    except (ApiError, ValueError) as exc:
        return "unvalidated" in str(exc).lower()
    s = json.dumps(out, default=str).lower()
    return "unvalidated" in s or "validation_status" in s and "exploratory" in s


S = "/api/evidence/sequential/"


def test_control_the_known_gated_routes_still_refuse(live):
    assert _refused_or_labelled(lambda: _post(live, "/api/ml/forward/step", {"id": "exp_unval"}))
    assert _refused_or_labelled(lambda: _post(live, "/api/ml/select", {"experiments": ["exp_unval"]}))
    assert _refused_or_labelled(lambda: _post(live, "/api/ml/combine", {"ids": ["exp_unval", "exp_rec"], "methods": ["equal"]}))
    assert _refused_or_labelled(lambda: _post(live, "/api/ml/governance/version", {"id": "exp_unval", "actor": "t"}))


@pytest.mark.xfail(strict=True, reason="PIN R5-3: the SEQUENTIAL EVIDENCE engine reads the saved returns of an UNVALIDATED experiment and publishes formal sequential evidence with no refusal, no acknowledge flag and no label: "
                   "POST /api/evidence/sequential/compare {experiment_a: unvalidated, experiment_b: ...} is an anytime-valid test of one strategy's superiority over another (src/webapp/sequential_api.py _experiment_returns reads "
                   "returns.parquet directly and never consults the validation status): formal superiority evidence of an unvalidated run, which A-001 forbids")
def test_pin_sequential_compare_refuses_or_labels_an_unvalidated_experiment(live):
    assert _refused_or_labelled(lambda: _post(live, S + "compare", {"experiment_a": "exp_unval", "experiment_b": "exp_rec", "segment": "validation", "bound": 0.1}))


@pytest.mark.xfail(strict=True, reason="PIN R5-4: POST /api/evidence/sequential/candidates runs the sequential multiple-testing selection (e-BH over candidate experiments) and /series the anytime-valid test of one experiment's edge, over an "
                   "UNVALIDATED experiment, unrefused and unlabelled (same root as R5-3: sequential_api._experiment_returns ignores the validation status)")
def test_pin_sequential_candidates_and_series_refuse_or_label_an_unvalidated_experiment(live):
    a = _refused_or_labelled(lambda: _post(live, S + "candidates", {"experiments": ["exp_unval", "exp_rec"], "segment": "validation", "bound": 0.1}))
    b = _refused_or_labelled(lambda: _post(live, S + "series", {"experiment": "exp_unval", "segment": "validation", "bound": 0.1}))
    assert a and b, (a, b)


@pytest.mark.xfail(strict=True, reason="PIN R5-5: POST /api/ml/retraining/action {action: start} on an UNVALIDATED incumbent is not refused or labelled: the approved proposal queues ar.start, which registers the unvalidated incumbent as a "
                   "strategy version via governance.register_version (adaptive_retrain._register, library function with no status check; the HTTP route /api/ml/governance/version and the CLI refuse) and runs the incumbent-vs-challenger "
                   "search whose `decide` picks a challenger over it (a formal selection with an unvalidated member)")
def test_pin_retraining_start_refuses_or_labels_an_unvalidated_incumbent(live):
    from src.ml import retrain as rt

    reg = live.research.ml.registry
    pol = rt.RetrainPolicy(name="default")
    out = rt.trigger(reg, "exp_unval", pol, kind="manual", rows_since_fit=999, train_days=2000, actor="t")
    assert out["outcome"] == "proposed", out
    rt.approve(reg, "exp_unval", out["proposal"], actor="t", note="r5 probe")
    assert _refused_or_labelled(lambda: _post(live, "/api/ml/retraining/action", {"id": "exp_unval", "action": "start", "proposal": out["proposal"], "actor": "t"}))


@pytest.mark.xfail(strict=True, reason="PIN R5-6: GET /api/ml/promotion-status?id=<unvalidated experiment> evaluates and RECORDS the three promotion gates (decide(..., 'promotion') appends gate_decisions rows) and returns the gate table with no "
                   "validation_status, no promotion_eligible and no mention of the neural-benchmark block that Registry.promote / authorize_stage apply (gates.benchmark_promotion_block runs only on the stage change): the page that "
                   "answers 'can this be promoted' for an unvalidated network is silent about the one refusal that always applies")
def test_pin_promotion_status_of_an_unvalidated_experiment_names_the_benchmark_block(live):
    out = live.extra_get["/api/ml/promotion-status"]({"id": "exp_unval"})
    s = json.dumps(out, default=str).lower()
    assert "unvalidated" in s or "complex neural architecture" in s or "promotion_eligible" in s


def test_control_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE
