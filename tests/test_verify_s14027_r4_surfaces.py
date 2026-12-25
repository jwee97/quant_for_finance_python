"""INDEPENDENT re-verification (round 4) of S14.0.27 vs amended A-001 (docs/spec_amendments.md). Round 3 closed the champion/combine/compare/experiment/Compare-runs pins. This file re-attacks every other surface that
can SHOW or CONSUME a saved neural/complex experiment that ran under flag/unvalidated, plus the status forgery / ordering helper and the scoped torch thread count.

Controls pass today (strict-xfail-free). Pins are strict xfail: each fails under --runxfail for the stated reason and must flip by decorator removal only. Synthetic data only; no protected holdout; isolated
roots (QUANT_APP_ROOT, the gate root and the registry point at tmp paths; nothing is written to the repository)."""
from __future__ import annotations

import json
import os
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import validation_status as vs
from src.ml import experiments as xp, model_selection as ms, registry as rg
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


def _log(reg, eid, kind, params, mode, sharpe, monkeypatch, parent_id=None):
    monkeypatch.setenv(ENV, mode)
    cfg = {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": kind, "params": params}, "signal": {"method": "rank"}}
    reg.log_experiment(eid, cfg, "h" + eid, "k", 0, parent_id=parent_id)
    reg.log_metrics(eid, {"validation": {"sharpe": sharpe}})
    d = Path(reg.get_experiment(eid)["artifact_dir"])
    rng = np.random.default_rng(sum(map(ord, eid)))
    pd.DataFrame({"net": rng.normal(0.0005, 0.01, 400), "segment": ["validation"] * 400}, index=pd.bdate_range("2020-01-01", periods=400)).to_parquet(d / "returns.parquet")
    seg = {"sharpe": sharpe, "ann_return": 0.1, "ann_vol": 0.1, "max_drawdown": -0.1, "n_days": 400}
    (d / "report.json").write_text(json.dumps({"name": eid, "config": {**cfg, "backtest": {"rebalance": "monthly"}}, "ic": {"all": {"mean": 0.01, "ir": 0.1}}, "overfit": {"generalization_score": 0.5}, "trials": {"dataset_trials": 1},
                                               "metrics": {"oos": {"ann_turnover": 1.0, "sharpe": sharpe}}, "segments": {"stats": {"validation": seg}}, "warnings": []}))


@pytest.fixture()
def reg(tmp_path, monkeypatch):
    r = Registry(tmp_path / "reg")
    _log(r, "ridge1", "ridge", {}, "flag", 1.0, monkeypatch)
    _log(r, "lstm_unval", "lstm", {"epochs": 1}, "flag", 9.0, monkeypatch)
    _log(r, "lstm_rec", "lstm", {"epochs": 1}, "enforce", 5.0, monkeypatch)
    return r


# ------------------------------------------------------------------------------------------------------------------ controls: ordering helper and forged status strings
def test_control_unrecognised_status_strings_rank_last_and_a_forged_passed_is_not_believed(reg):
    assert vs.rank("benchmark_passed ") == vs.rank("BENCHMARK_PASSED") == vs.rank("passed") == vs.UNKNOWN_RANK == vs.rank("unvalidated")
    assert vs.rank("unknown/legacy") == vs.rank("benchmark_failed") == vs.rank("benchmark_incomplete") == vs.rank("benchmark_status_unrecorded") == 2
    d = Path(reg.get_experiment("lstm_unval")["artifact_dir"]) / "benchmark_status.json"
    for forged in ({"validation_status": "benchmark_passed", "neural_kinds": ["lstm"]}, {"validation_status": "benchmark_passed", "promotion_eligible": True, "neural_kinds": ["lstm"]}):
        d.write_text(json.dumps(forged))
        assert reg.benchmark_status_of(reg.get_experiment("lstm_unval")) in ("benchmark_recorded", "unvalidated")       # a stored string is never promoted to benchmark_passed
    for junk in ("[]", "null", "42", '"unvalidated"', "{"):
        d.write_text(junk)
        assert reg.benchmark_status_of(reg.get_experiment("lstm_unval")) == "unvalidated"                                # unreadable / non-object records fail closed


def test_control_the_acknowledge_flag_is_literal_true_only_and_cannot_turn_an_exploratory_pair_into_a_formal_one(reg, monkeypatch):
    from src.ml import champion as ch
    kw = dict(universe_version="v1", horizon=1, looks=[40], alpha=0.05, rule="obrien_fleming", actor="t")
    ex = ch.register(reg, champion="ridge1", challenger="lstm_unval", acknowledge_unvalidated=True, **kw)
    with pytest.raises(ch.ChampionError, match="UNVALIDATED"):                                                      # re-registering the same declaration without the flag is still refused, never returns the exploratory pair
        ch.register(reg, champion="ridge1", challenger="lstm_unval", **kw)
    assert ex["exploratory"] is True


def test_control_the_route_acknowledge_flag_must_be_the_json_boolean_true(tmp_path, monkeypatch):
    from src.webapp.api import ApiError
    from tests.ml_helpers import make_bundle as mb
    from tests.test_webapp_assets_ml import _app

    app = _app(tmp_path / "app", lambda config: mb(n_assets=4, n=300, seed=1, alpha=0.0, macro=False), root=tmp_path / "app")
    r = app.research.ml.registry
    _log(r, "ridge1", "ridge", {}, "flag", 1.0, monkeypatch)
    _log(r, "lstm_unval", "lstm", {"epochs": 1}, "flag", 9.0, monkeypatch)
    body = {"champion": "ridge1", "challenger": "lstm_unval", "universe_version": "v1", "horizon": 5, "looks": [10, 20], "actor": "t"}
    for flag in ("true", 1, "yes", [True]):
        with pytest.raises(ApiError, match="UNVALIDATED"):
            app.extra_post["/api/ml/champion/register"]({**body, "acknowledge_unvalidated": flag})
        with pytest.raises(ApiError, match="UNVALIDATED"):
            app.extra_post["/api/ml/combine"]({"ids": ["ridge1", "lstm_unval"], "methods": ["equal"], "acknowledge_unvalidated": flag})


def test_control_a_registered_exploratory_pair_has_its_own_id_and_every_look_is_exploratory(reg, monkeypatch):
    from src.ml import champion as ch
    pair = ch.register(reg, champion="ridge1", challenger="lstm_unval", universe_version="v1", horizon=1, looks=[40], actor="t", acknowledge_unvalidated=True)
    formal = ch.register(reg, champion="ridge1", challenger="lstm_rec", universe_version="v1", horizon=1, looks=[40], actor="t")
    assert pair["pair_id"] != formal["pair_id"] and pair["exploratory"] is True and formal["exploratory"] is False
    series = pd.DataFrame({"champion": np.zeros(40), "challenger": 0.15 + np.random.default_rng(0).normal(0, 0.02, 40)}, index=pd.bdate_range("2021-01-01", periods=40))
    monkeypatch.setattr(ch, "paired_series", lambda registry, p: series)
    assert ch.look(reg, pair["pair_id"], actor="t")["verdict"].startswith("exploratory_")


# ------------------------------------------------------------------------------------------------------------------ pins
@pytest.mark.xfail(strict=True, reason="PIN R4-1: the research workspace (POST /api/research/artifact/save {experiment}, /compare, /export csv|markdown, the Saved research page) keeps an UNVALIDATED neural experiment as a "
                   "ml_experiment study and ranks / exports it next to validated ones: the artifact, the comparison and the CSV / Markdown export carry no validation status and nothing is refused (src/research/extract.py ml_artifact has no status; the "
                   "comparison is the platform's formal side-by-side evidence view)")
def test_pin_research_workspace_save_compare_export_carry_the_status_or_refuse(tmp_path, monkeypatch):
    from src.webapp.api import ApiError
    from tests.ml_helpers import make_bundle as mb
    from tests.test_webapp_assets_ml import _app

    app = _app(tmp_path / "app", lambda config: mb(n_assets=4, n=300, seed=1, alpha=0.0, macro=False), root=tmp_path / "app")
    r = app.research.ml.registry
    _log(r, "ridge1", "ridge", {}, "flag", 1.0, monkeypatch)
    _log(r, "lstm_unval", "lstm", {"epochs": 1}, "flag", 9.0, monkeypatch)
    post = app.extra_post
    s = post["/api/research/session/create"]({"name": "S", "context": {}})["session"]
    ids = []
    try:
        for e in ("ridge1", "lstm_unval"):
            ids.append(post["/api/research/artifact/save"]({"session": s["id"], "experiment": e})["artifact"]["id"])
    except ApiError as exc:                                                                                              # a refusal naming the status is a pass
        assert "unvalidated" in str(exc).lower()
        return
    texts = [json.dumps(app.extra_get["/api/research/artifact"]({"id": ids[1]}), default=str), json.dumps(post["/api/research/compare"]({"artifacts": ids}), default=str),
             json.dumps(post["/api/research/export"]({"artifacts": ids, "format": "csv"}), default=str), json.dumps(post["/api/research/export"]({"artifacts": ids, "format": "markdown"}), default=str)]
    assert all("unvalidated" in t.lower() for t in texts), [("unvalidated" in t.lower()) for t in texts]


@pytest.mark.xfail(strict=True, reason="PIN R4-2: a child experiment inherits NOTHING of its parent's validation status: Registry.log_experiment derives the status from the CURRENT process gate mode alone, so an experiment derived "
                   "(parent_id) from an UNVALIDATED run but logged under the default enforce gate is stored with gate_mode enforce / validation_status null and reads as benchmark_recorded: re-backtest, meta-label, improvement arms, "
                   "combinations of saved predictions launder the status (A-001: must not launder downstream eligibility). The HTTP routes refuse the parent unless acknowledged; once acknowledged the child is clean for every later surface")
def test_pin_a_child_of_an_unvalidated_experiment_is_not_recorded_as_recorded(reg, monkeypatch):
    _log(reg, "child_of_unval", "lstm", {"epochs": 1}, "enforce", 3.0, monkeypatch, parent_id="lstm_unval")
    assert reg.benchmark_status_of(reg.get_experiment("child_of_unval")) == "unvalidated", "child of an unvalidated parent reads as " + reg.benchmark_status_of(reg.get_experiment("child_of_unval"))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A real ridge and a real 1-epoch LSTM walk-forward experiment, the LSTM trained under flag (unvalidated). Isolated root; env restored."""
    root = tmp_path_factory.mktemp("r4root")
    old = {k: os.environ.get(k) for k in (ENV, "QUANT_APP_ROOT")}
    prior = gate.ROOT
    os.environ["QUANT_APP_ROOT"] = str(root)
    gate.configure(root)
    warnings.filterwarnings("ignore")
    os.environ[ENV] = "flag"
    try:
        bundle = make_bundle(8, 1250, seed=33, alpha=1.0)
        r = rg.Registry(tmp_path_factory.mktemp("r4reg") / "ml")
        ids = {}
        for name, model in (("ridge", {"kind": "ridge", "params": {"alpha": 10.0}}), ("lstm", {"kind": "lstm", "params": {"epochs": 1}})):
            ids[name] = xp.run_experiment({**BASE, "name": name, "model": model}, bundle=bundle, registry=r, explain=False, robustness=False, final_model=False).id
        yield r, ids, bundle
    finally:
        gate.ROOT = prior
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_control_the_real_lstm_under_flag_is_unvalidated_and_the_real_ridge_is_not(trained):
    r, ids, _ = trained
    assert r.benchmark_status_of(r.get_experiment(ids["lstm"])) == "unvalidated" and r.benchmark_status_of(r.get_experiment(ids["ridge"])) == "not_applicable"


@pytest.mark.xfail(strict=True, reason="PIN R4-3: xp.rebacktest (POST /api/ml/rebacktest after an acknowledgement, `quant ml-rebacktest`) of a real UNVALIDATED LSTM experiment run under the default enforce gate saves a child whose status is "
                   "benchmark_recorded: the unvalidated label is laundered by one acknowledged re-backtest (same root as R4-2, shown end to end on a real trained network)")
def test_pin_rebacktest_of_a_real_unvalidated_experiment_does_not_launder_it(trained, monkeypatch):
    r, ids, bundle = trained
    monkeypatch.delenv(ENV, raising=False)                                                                              # the default (enforce) gate, as in a normal server process
    try:
        child = xp.rebacktest(r, ids["lstm"], {"name": "child"}, bundle=bundle)
    except xp.ExperimentError:
        return                                                                                                          # a refusal is a pass
    assert r.benchmark_status_of(r.get_experiment(child.id)) == "unvalidated"


@pytest.mark.xfail(strict=True, reason="PIN R4-4: POST /api/ml/select and ms.select_saved / `quant ml-select` run the constrained model SELECTION (the formal strategy-selection pipeline named in A-001) over saved experiments and "
                   "return `selected`: an UNVALIDATED neural experiment is selected with no refusal and no per-candidate or overall validation status in the stored record (verified: selected == the real LSTM's id)")
def test_pin_model_selection_refuses_or_labels_an_unvalidated_candidate(trained):
    r, ids, _ = trained
    try:
        out = ms.select_saved(r, [ids["lstm"]], ms.SelectionPolicy(eligibility=ms.Eligibility(min_net_sharpe=None)), store=False)
    except ms.SelectionError:
        return
    assert out["selected"] == ids["lstm"], "the control premise: the unvalidated network is the selection"
    assert "unvalidated" in json.dumps(out, default=str).lower(), "selected with no validation label"


@pytest.mark.xfail(strict=True, reason="PIN R4-5: the improvement / comparison cards (POST /api/ml/improvement-experiment, cmp.run) train a baseline and candidates under the process gate mode and publish per-candidate verdicts "
                   "(`supported_on_development`) and a ladder; with an UNVALIDATED (flag) neural arm the card, its results and the stored record say nothing about validation status and nothing is refused (the fixer's "
                   "limitation says they do not read member statuses; judged: a verdict of candidate-over-baseline is the superiority statement A-001 forbids for an unvalidated run)")
def test_pin_improvement_card_with_an_unvalidated_arm_is_labelled_or_refused(tmp_path, monkeypatch):
    from src.ml import comparison as cp

    monkeypatch.setenv(ENV, "flag")
    base = {"dataset": {"feature_groups": ["price", "momentum"], "target": "fwd_ret_5"}, "split": {"min_train_days": 400, "refit_every": 63}, "model": {"kind": "lstm", "params": {"epochs": 1}}}
    reg = rg.Registry(tmp_path / "ml")
    card = cp.new_card(hypothesis="h", family="target", baseline=base, candidates=[{"dataset": {"target": "excess_ret_5"}}], study_id="s", one_change_description="target")
    cp.freeze(reg, card)
    try:
        out = cp.run(reg, card["card_id"], bundle=make_bundle(8, 1250, seed=3, alpha=1.0))
    except (cp.ComparisonError, ValueError) as exc:
        assert "unvalidated" in str(exc).lower()
        return
    assert "unvalidated" in json.dumps(out, default=str).lower()


@pytest.mark.xfail(strict=True, reason="PIN R4-6: `quant ml-forward` (src/ml/cli.py cmd_forward) commits the signal of an UNVALIDATED neural experiment to the immutable PROSPECTIVE ledger with no refusal and no label, although the same "
                   "operation over HTTP (/api/ml/forward/step) refuses it unless acknowledged: the CLI is a second entry to the same ledger and bypasses the policy")
def test_pin_cli_forward_refuses_or_labels_an_unvalidated_experiment(reg, monkeypatch, tmp_path, capsys):
    from src.ml import cli as mlcli
    from src.ml import monitoring as mon

    calls = []

    class FakeTracker:
        def __init__(self, registry, experiment, *a, **k):
            calls.append(experiment)

        def step(self, bundle, as_of, capital):
            return {"date": "2021-01-04", "commitment": {"status": "committed", "classification": "prospective", "why": "x"}}

        def settle(self, bundle, as_of):
            return []

        def summary(self, bundle, as_of, monitor=True):
            return {"alerts": [], "ledger": {}}

    monkeypatch.setattr(mon, "ForwardTracker", FakeTracker)
    args = types.SimpleNamespace(registry=str(reg.root), prices=None, experiment="lstm_unval", as_of=None, capital=1e5, no_record=False, json=False)
    code = mlcli.cmd_forward(args, {})
    shown = capsys.readouterr()
    assert code != 0 or "unvalidated" in (shown.out + shown.err).lower(), f"committed to the prospective ledger (exit {code}) with no refusal and no label; tracker called for {calls}"


@pytest.mark.xfail(strict=True, reason="PIN R4-7: `quant sweep` (src/cli.py cmd_sweep) prints the grid's comparison board with a hard-coded column subset that drops the `validation` column ExperimentManager.compare carries, so a sweep that "
                   "includes UNVALIDATED neural variants is shown ranked on Sharpe / deflated Sharpe with no status (leaderboard / compare CLI commands show it)")
def test_pin_cli_sweep_board_shows_the_validation_column(monkeypatch):
    import src.cli as cli

    frame = pd.DataFrame({"run_id": ["a", "b"], "name": ["n1", "n2"], "sharpe": [9.0, 1.0], "gross_sharpe": [9.0, 1.0], "max_drawdown": [-0.1, -0.1], "ann_turnover": [1.0, 1.0], "deflated_sharpe_probability": [0.9, 0.5],
                          "n_trials": [2, 2], "validation": ["unvalidated", "no_gated_model"]}, index=["a", "b"])

    class FakeManager:
        def __init__(self, *a, **k):
            pass

        def sweep(self, *a, **k):
            return ["a", "b"]

        def compare(self, ids):
            return frame

    shown = []
    monkeypatch.setattr(cli, "ExperimentManager", FakeManager)
    monkeypatch.setattr(cli, "_print_frame", lambda df, *a, **k: shown.append(df))
    monkeypatch.setattr(cli, "_bundle", lambda *a, **k: None)
    args = types.SimpleNamespace(spec=None, grid=["model.name=a,b"], group="g", no_validate=True, backend="sequential", jobs=1, force=False, prices=None)
    monkeypatch.setattr(cli, "_spec_from_args", lambda a: {"name": "x", "evaluation": {}})
    import src.framework.experiments as fe
    monkeypatch.setattr(fe, "expand_grid", lambda base, grid: [{"name": "x"}, {"name": "y"}])
    cli.cmd_sweep(args, {})
    assert shown and "validation" in shown[-1].columns


@pytest.mark.xfail(strict=True, reason="PIN R4-8: vs.rank / vs.weakest raise TypeError on an unhashable status (a list / dict from a forged or corrupt record), instead of ranking it last as the stated 'unrecognised statuses rank last "
                   "(fail closed)': a leaderboard over such a row crashes rather than demotes it")
def test_pin_the_order_helper_fails_closed_for_an_unhashable_status():
    assert vs.rank(["unvalidated"]) == vs.UNKNOWN_RANK and vs.rank({"a": 1}) == vs.UNKNOWN_RANK
    assert vs.weakest(["benchmark_passed", ["x"]]) == ["x"]


# ------------------------------------------------------------------------------------------------------------------ torch threads
def test_control_single_thread_restores_after_exceptions_base_exceptions_and_nesting():
    torch = pytest.importorskip("torch")
    from src.utils.torch_threads import restoring_threads, single_thread

    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        for exc in (RuntimeError, KeyboardInterrupt, SystemExit, GeneratorExit):
            with pytest.raises(exc):
                with single_thread(1):
                    raise exc("x")
            assert torch.get_num_threads() == 3, exc
        with single_thread(2):
            assert torch.get_num_threads() == 2
            with single_thread(1):
                assert torch.get_num_threads() == 1
                with single_thread(1):
                    pass
            assert torch.get_num_threads() == 2
        assert torch.get_num_threads() == 3

        @restoring_threads(1)
        def boom():
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            boom()
        assert torch.get_num_threads() == 3

        @restoring_threads(1)
        def gen():                                                                                                      # a decorated generator function runs the body outside the context: the count is restored at once
            yield torch.get_num_threads()

        assert next(iter(gen())) == 3
    finally:
        torch.set_num_threads(before)


def test_control_no_other_unrestored_torch_thread_setting_in_src():
    interop = [str(p.relative_to(REPO)) for p in (REPO / "src").rglob("*.py") if "set_num_interop_threads(" in p.read_text()]
    assert interop == [], interop
    allowed = {"src/utils/torch_threads.py", "src/utils/resources.py", "src/ml/deep/trainer.py", "src/utils/threads.py"}
    bad = [str(p.relative_to(REPO)) for p in (REPO / "src").rglob("*.py") if "torch.set_num_threads(" in p.read_text() and str(p.relative_to(REPO)) not in allowed]
    assert bad == [], bad


def test_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE
